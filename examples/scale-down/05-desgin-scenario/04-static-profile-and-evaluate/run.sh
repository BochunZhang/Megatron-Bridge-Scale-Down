#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
cd "$root"
mcore="$root/3rdparty/Megatron-LM"
tool="$mcore/tools/fsdp_overlap"
build="${TMPDIR:-/tmp}/fsdp-static-$UID-$(sha256sum "$tool/nccl.patch" | cut -c1-10)"
nsys=${NSYS_BIN:-"$root/NsightSystems-2026.6.1/bin/nsys"}
if [[ ! -x $nsys ]]; then nsys=nsys; fi
name="agprofile-$(date +%Y%m%d-%H%M%S)-$$"
out="$root/results/scale-down/05-desgin-scenario/04-static-profile-and-evaluate/$name"
mkdir -p "$out"
echo "RUN $out"
archive() {
    rc=$?
    echo "$rc" > "$out/exit.rc"
    (cd "$out" && zip -qr "$root/$name.zip" . -x "*.sqlite*" "*.nsys-rep")
    echo "Saved $name.zip rc=$rc"
}
trap archive EXIT
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
bash "$here/build.sh" "$build" 2>&1 | tee "$out/build.log"
export PYTHONPATH="$mcore:$root/src:${PYTHONPATH:-}"
export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_GRAPH_REGISTER=0 NCCL_MULTIMEM_MBARRIER=1
export MCORE_FSDP_PERSISTENT_CTAS=4 NVTE_FWD_LAYERNORM_SM_MARGIN=4 NVTE_BWD_LAYERNORM_SM_MARGIN=4
export CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_DEVICE_MAX_COPY_CONNECTIONS=32
unset NCCL_SYM_CTAS NCCL_SYM_KERNEL NCCL_ALGO NCCL_CTA_POLICY NCCL_SYM_CE_THRESHOLD
unset NCCL_SYM_AG_STMC_PAUSE_CYCLES NCCL_SYM_RS_LDMC_PAUSE_CYCLES FSDP3_MULTIMEM_TRACE_DIR
export OMP_NUM_THREADS=4
source "$root/scripts/scale-down/common/gloo_socket_ifname.sh"
resolve_gloo_socket_ifname 1
stage() {
    local phase=$1 iters=$2 policy=$3
    local dir="$case_dir/$phase"
    mkdir -p "$dir"
    echo "STAGE $case_name $phase $(date -Is)"
    local preload="$build/sdk/build/lib/libnccl.so.2"
    unset FSDP_GRAPH_EDGES
    case $phase in
        measure|nvbit) preload+=":$build/fsdp_overlap.so" ;;
        apply) export FSDP_GRAPH_EDGES="$build/edges.so" ;;
    esac
    local args=(
        scripts/training/run_recipe.py --recipe "$recipe" --mode pretrain --dataset mock --step-func llm_step
        model.num_layers=8 model.linear_attention_freq=1 model.mtp_num_layers=0
        model.seq_length="$seq" dataset.seq_length="$seq" dataset.blend=null
        train.train_iters="$iters" train.global_batch_size="$((16 / cp))" train.micro_batch_size=1
        scheduler.lr_warmup_iters=1 scheduler.lr_decay_iters="$iters"
        validation.eval_iters=0 validation.eval_interval=0 checkpoint.save=null checkpoint.load=null
        model.tensor_model_parallel_size=1 model.sequence_parallel=false model.pipeline_model_parallel_size=1
        model.context_parallel_size="$cp" model.cp_comm_type=p2p
        model.expert_model_parallel_size="$ep" model.expert_tensor_parallel_size=1
        model.recompute_granularity=null model.recompute_method=null model.recompute_num_layers=null
        model.recompute_modules=[] model.fine_grained_activation_offloading=false model.offload_modules=[]
        dist.use_megatron_fsdp=true ddp.use_megatron_fsdp=true checkpoint.ckpt_format=fsdp_dtensor
        dist.create_all_gather_group=false dist.create_reduce_scatter_group=false
        ddp.use_distributed_optimizer=true ddp.nccl_ub=true ddp.data_parallel_sharding_strategy=optim_grads_params
        ddp.average_in_collective="$avg" ddp.overlap_grad_reduce=true ddp.overlap_param_gather=true
        comm_overlap.overlap_grad_reduce=true comm_overlap.overlap_param_gather=true
        ddp.grad_reduce_in_fp32=true ddp.disable_symmetric_registration=false
        'ddp.megatron_fsdp_grad_comm_dtype={_target_:megatron.bridge.utils.activation_map.str_to_dtype,name:bf16}'
        ddp.fsdp_double_buffer=true ddp.megatron_fsdp_max_pool_double_buffer=true
        ddp.fsdp_db_use_persist_buf_on_alloc_fail=true ddp.fsdp3_persistent_kernel_rs_ag=true
        ddp.fsdp_all_gather_only=true ddp.fsdp3_ag_rs_overlap=false ddp.fsdp3_ag_warps=0 ddp.fsdp3_rs_warps=0
        ddp.fsdp3_launch_comm_first=true ddp.fsdp3_strong_sync=true
        model.cuda_graph_impl=full_iteration model.cuda_graph_scope=null model.cuda_graph_modules=[]
        model.cuda_graph_warmup_steps=3 ddp.megatron_fsdp_cuda_graph_mode=true
        ddp.fsdp_all_gather_in_start_param_sync=false rerun_state_machine.check_for_nan_in_loss=false
        ddp.check_for_nan_in_grad=false logger.log_interval=1 logger.tensorboard_dir=null
        logger.save_config_filepath="$dir/config.yaml" "ddp.fsdp_overlap_specification='$policy'"
        "${extra[@]}"
    )
    local profile=()
    if [[ $phase == inventory || $phase == apply ]]; then
        args+=(profiling.use_nsys_profiler=true profiling.profile_step_start=8
            profiling.profile_step_end=10 'profiling.profile_ranks=[0,1,2,3]' profiling.nvtx_ranges=true)
        profile=("$nsys" profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none
            --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop
            --export=sqlite --force-overwrite=true --output="$dir/trace")
    fi
    printf '%q\n' "${profile[@]}" > "$dir/profiler.txt"
    printf '%q '  "${args[@]}" > "$dir/command.txt"
    "${profile[@]}" uv run --active --no-sync python -m torch.distributed.run --standalone --nproc_per_node=4 --no-python \
        env LD_PRELOAD="$preload" "${VIRTUAL_ENV:?}/bin/python" "${args[@]}" 2>&1 | tee "$dir/train.log"
    if [[ $phase == inventory || $phase == apply ]]; then
        python3 "$here/kernels.py" "$dir/trace.sqlite" "$dir/kernels.csv"
    fi
}
nvcc -std=c++17 -O3 -arch=sm_100 -Xcompiler -fPIC -shared "$tool/edge.cu" -o "$build/edges.so"
if [[ ${1:-} == --dispatch-only ]]; then
    export FSDP_DISPATCH_ONLY=1
    shift
    [[ ${1:-} == --reuse && ${3:-} == moe ]] || exit 2
fi
if [[ ${1:-} == --reuse ]]; then
    REUSE_RUN=${2:?prior run name}
    [[ $REUSE_RUN =~ ^(static|agprofile)-[0-9]+-[0-9]+-[0-9]+$ ]] || exit 2
    shift 2
fi
if (( ! $# )); then set -- moe cp4; fi
for case_name in "$@"; do
    cp=1 ep=1 seq=4096 avg=true extra=()
    recipe=qwen35_text_27b_pretrain_4gpu_gb200_bf16_fsdp1_config
    case $case_name in
        dense) ;;
        cp4) cp=4 seq=16384 ;;
        moe)
            # Top-8 of eight always routes every token to both local experts.
            # Four ranks x 4096 tokens x two experts = 32768 slots per rank.
            ep=4 avg=false
            recipe=qwen35_text_35b_a3b_pretrain_4gpu_gb200_bf16_fsdp1_config
            extra=(model.num_moe_experts=8 model.moe_layer_freq=1 model.moe_router_topk=8
                model.moe_token_dispatcher_type=flex model.moe_flex_dispatcher_backend=ncclep
                model.moe_flex_dispatcher_num_sms=null model.moe_expert_rank_capacity_factor=1.0
                model.moe_ncclep_static_shape=true model.use_transformer_engine_op_fuser=false
                model.moe_grouped_gemm=true model.moe_pad_expert_input_to_capacity=false) ;;
        *) exit 2 ;;
    esac
    case_dir="$out/$case_name"
    if [[ -n ${REUSE_RUN:-} && -f ${out%/*}/$REUSE_RUN/$case_name/r3.json ]]; then
        prior="${out%/*}/$REUSE_RUN/$case_name"
        mkdir -p "$case_dir"
        cp -r "$prior/inventory" "$prior"/r[0-3].json "$case_dir/"
        if [[ -f $prior/r3.measure.policy.json ]]; then
            cp "$prior"/r*.measure*.json "$case_dir/"
            cp -r "$prior/measure" "$case_dir/"
            if [[ -d $prior/nvbit ]]; then cp -r "$prior/nvbit" "$case_dir/nvbit"; else cp -r "$prior/apply" "$case_dir/nvbit"; fi
            stage apply 12 "$case_dir/r{rank}.measure.policy.json"
            continue
        fi
        echo "Reusing $prior" | tee "$case_dir/reuse.txt"
    else
        stage inventory 12 "inventory:$case_dir/r{rank}.json"
    fi
    uv run --active --no-sync python "$tool/calibrate.py" "$case_dir"/r[0-3].json \
        --match 'nvjet|gemm|Gemm|GEMM|Norm|norm|ncclDevKernel|dispatch|combine|Dispatch|Combine|flash|fmha' --repeats 3 --threshold 0.05
    stage measure 24 "$case_dir/r{rank}.measure.json"
    stage nvbit 12 "$case_dir/r{rank}.measure.policy.json"
    stage apply 12 "$case_dir/r{rank}.measure.policy.json"
done
