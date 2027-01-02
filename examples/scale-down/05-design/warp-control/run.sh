#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
if [[ $# == 2 && $2 == --mbarrier ]]; then
    exec bash "$here/../../05-desgin-scenario/run.sh" "$@"
fi
[[ $# == 1 ]] || exit 2
case "$1" in
    02-sm-checkpoint) checkpoint=1; label=latency ;;
    03-local-pause) checkpoint=0; label=local ;;
    *) exit 2 ;;
esac
n=${REPEATS:-30}
delay=${DELAY_NS:-20000}
[[ ${GPUS:-4} == 4 && $n =~ ^[1-9][0-9]{0,2}$ && $delay =~ ^[1-9][0-9]{0,5}$ ]] || exit 2
echo "case=$label gpus=4 repeats=$n delay_ns=$delay checkpoint=$checkpoint"
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
sdk=${NCCL_HOME:-"$root/results/gb200-pause-01/sdk/build-bitmap-probe"}
sdk=$(cd "$sdk" && pwd -P)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_MODULE_LOADING=EAGER NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_DEBUG=WARN
export NCCL_CUMEM_ENABLE=1 NCCL_SYM_TMA_ENABLE=0 NCCL_SYM_CE_THRESHOLD=9223372036854775807
export NCCL_SYM_KERNEL='AllGather:AllGather_STMC;ReduceScatter:ReduceScatter_LDMC'
unset NCCL_SYM_CTAS NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_ALGO NCCL_PROTO CUDA_LAUNCH_BLOCKING
nsys=${NSYS_BIN:-"$root/NsightSystems-2026.6.1/bin/nsys"}
[[ -x $nsys ]] || nsys=nsys
out="$root/results/scale-down/05-design/$1/warp-$checkpoint-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$(dirname "$out")"
mkdir "$out"
cd "$out"
echo "$out"
trap 'echo $? >exit.rc' EXIT
sha256sum "$here"/*.{cu,cuh,py,sh} "$sdk/lib/libnccl.so.2" >inputs.txt
nvcc -std=c++17 -O3 -arch=sm_100 -DCHECKPOINT="$checkpoint" -DDELAY_NS="$delay" -I"$sdk/include" "$here/bench.cu" -L"$sdk/lib" -lnccl -L"$CUDA_HOME/lib64/stubs" -lcuda -o bench 2>&1 | tee build.log
timeout 180 ./bench "$n" 1 2>&1 | tee timing.log
timeout 240 "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --gpu-metrics-devices=0 --gpu-metrics-frequency=100000 \
    --gpu-metrics-set="file:$root/examples/gb200/nvls-fused-ag-rs/gb200-nvlink-bytes.config" \
    --export=sqlite --stats=false -o counters ./bench "$n" 0 2>&1 | tee profile.log
python3 "$here/report.py" counters.sqlite "$n" | tee summary.txt
echo 0 >exit.rc
zip -q "$root/${out##*/}.zip" *.csv *.txt *.log exit.rc
echo "Saved ${out##*/}.zip"
