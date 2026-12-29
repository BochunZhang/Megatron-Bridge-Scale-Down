# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sourced after the shared build and allocator gates in h800.sbatch.
version=2.32.2
if [[ $mode == paired4 ]]; then version=2.32.3; fi
[[ $(basename "$(realpath "$prefix/lib/libnccl.so.2")") == "libnccl.so.$version" ]]
if [[ $phase == build ]]; then
    stage compile
    nvcc -std=c++17 -O3 -arch=sm_90 -lineinfo --cudart=shared -I"$prefix/include" \
        "$suite/native4/native.cu" -L"$prefix/lib" -Xlinker -rpath -Xlinker "$prefix/lib" -lnccl \
        -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$job/native" 2>&1 | tee "$job/nvcc.log"
    cd "$job"
    echo "$version" >native-version.txt
    sha256sum native native-version.txt >binary.sha256
    verify
    stage build-complete
    return 0
fi

cd "$job"
sha256sum -c binary.sha256
ldd ./native | tee linked.txt
test "$(realpath "$(awk '/libnccl.so.2 =>/ {print $3}' linked.txt)")" = "$(realpath "$FSDP3_PERSISTENT_NCCL_LIB")"
unset NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_CTA_POLICY NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS NCCL_NCHANNELS
export NCCL_SYM_KERNEL='allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC'
export NCCL_SYM_CTAS=4 NCCL_SYM_CE_THRESHOLD=9223372036854775807 NCCL_SYM_TMA_ENABLE=0
export NCCL_LAUNCH_ORDER_IMPLICIT=1 NCCL_GRAPH_MIXING_SUPPORT=1 NCCL_GRAPH_STREAM_ORDERING=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ENV,INIT,TUNING
metrics="$workdir/bridge/examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/nvlink.config"
runner=("$UV_PROJECT_ENVIRONMENT/bin/python" "$workdir/bridge/$suite/native4/ranks.py" "$job/native")
nsys --version
for run in time profile; do
    stage "$run"
    export NCCL_DEBUG_FILE="$job/$run-nccl-%p.log"
    cmd=()
    if [[ $run == profile ]]; then
        cmd=(nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-event-trace=false
             --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node
             --gpu-metrics-devices=cuda-visible --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency=100000
             --output="$job/metrics" --export=none --stats=false)
    fi
    rc=0
    "${cmd[@]}" "${runner[@]}" "$run" 2>&1 | tee "$run.log" || rc=$?
    verify
    sha256sum -c binary.sha256
    (( rc == 0 )) || exit "$rc"
    [[ $(grep -c '^VERIFIED rank=' "$run.log") == 4 ]]
    for kernel in AllGather_STMC ReduceScatter_LDMC; do
        grep -hF "Kernel $kernel nchannels 4 nthreads 512 nWorks 1" "$run"-nccl-*.log | tee -a launch.log
    done
    sha256sum "$run"-*.csv "$run".log "$run"-nccl-*.log >"$run.sha256"
done
test -s metrics.nsys-rep
sha256sum -c time.sha256 profile.sha256
sha256sum metrics.nsys-rep launch.log time.sha256 profile.sha256 >capture.sha256
stage complete
