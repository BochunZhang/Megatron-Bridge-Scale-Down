#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../.." && pwd -P)
mb=0
label=
for arg in "$@"; do
    case "$arg" in
        --mbarrier) [[ $mb == 0 ]] || exit 2; mb=1 ;;
        *) [[ -z $label ]] || exit 2; label=$arg ;;
    esac
done
label=${label:-all}
isolated=0
stage=05-desgin-scenario
layout=unified
case "$label" in
    all) id=0 ;;
    bandwidth) id=4 ;;
    01-local-pause) id=1 ;;
    02-global-pause) id=2 ;;
    03-sm-checkpoint) id=3 ;;
    01-bitmap) id=2; isolated=2 ;;
    02-sm-checkpoint) id=3; isolated=3 ;;
    03-local-pause) id=1; isolated=1 ;;
    *) exit 2 ;;
esac
if (( isolated )); then
    [[ $mb == 1 ]] || exit 2
    stage="05-design/$label"
fi
if (( mb )); then layout=mbarrier; fi
ctas=${MBARRIER_CTAS:-4}
[[ $ctas =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || { echo "MBARRIER_CTAS must be 1..32" >&2; exit 2; }
policy=${BITMAP_01:-1}
[[ $policy =~ ^[01]$ ]] || exit 2
mib=${BROADCAST_MIB:-128}
[[ $mib =~ ^(16|32|64|128|256)$ ]] || exit 2
n=${REPEATS:-30}
delay=${DELAY_NS:-20000}
[[ ${GPUS:-4} == 4 && $n =~ ^[1-9][0-9]{0,2}$ && $delay =~ ^[1-9][0-9]{0,5}$ ]] || exit 2
echo "case=$label gpus=4 repeats=$n delay_ns=$delay mbarrier=$mb isolated=$isolated ctas=$ctas"
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
sdk=${NCCL_HOME:-"$root/results/gb200-pause-01/sdk/build-bitmap-probe"}
sdk=$(cd "$sdk" && pwd -P)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_MODULE_LOADING=EAGER NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_DEBUG=WARN
export NCCL_CUMEM_ENABLE=1 NCCL_SYM_TMA_ENABLE=0 NCCL_SYM_CE_THRESHOLD=9223372036854775807
export NCCL_SYM_KERNEL='AllGather:AllGather_STMC;ReduceScatter:ReduceScatter_LDMC'
unset NCCL_SYM_CTAS NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_ALGO NCCL_PROTO CUDA_LAUNCH_BLOCKING
suffix=$id
if (( mb )); then suffix="$id-$isolated-c$ctas"; fi
name="$layout-$suffix-$(date +%Y%m%d-%H%M%S)-$$"
out="$root/results/scale-down/$stage/$name"
mkdir -p "$(dirname "$out")"
mkdir "$out"
cd "$out"
echo "$out"
trap 'echo $? >exit.rc' EXIT
sha256sum "$here"/*.{cu,cuh,py,sh} "$here"/../05-design/{warp-control,persistent-kernel-with-pause}/*.cuh "$here"/../05-design/persistent-kernel-with-pause/state.h "$sdk/lib/libnccl.so.2" >inputs.txt
if (( mb )); then
    sha256sum "$here"/../04-motivation/07-ag-rs-sync/{kernel.cuh,sync_layout.h} >>inputs.txt
fi
echo "CTAS=$ctas MBARRIER=$mb ISOLATED=$isolated BITMAP_01=$policy BROADCAST_MIB=$mib DELAY_NS=$delay REPEATS=$n" >config.txt
nvcc -std=c++17 -O3 -arch=sm_100 -DBITMAP_01="$policy" -DBROADCAST_MIB="$mib" -DAGRS_SYNC_CTAS="$ctas" -DUSE_MBARRIER="$mb" -DISOLATED="$isolated" -DCHECKPOINT=0 -DDELAY_NS="$delay" -I"$sdk/include" "$here/scenario.cu" -L"$sdk/lib" -lnccl -L"$CUDA_HOME/lib64/stubs" -lcuda -lcublas -o bench 2>&1 | tee build.log
if [[ $id != 4 ]]; then
    timeout 300 ./bench "$n" "$id" 2>&1 | tee timing.log
    python3 "$here/report.py" "$n" "$id" "$mb" "$isolated" | tee summary.txt
fi
if [[ $id == 4 || $isolated != 0 ]]; then
    nsys=${NSYS_BIN:-"$root/NsightSystems-2026.6.1/bin/nsys"}
    [[ -x $nsys ]] || nsys=nsys
    timeout 300 "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --gpu-metrics-devices=0 --gpu-metrics-frequency=100000 \
        --gpu-metrics-set="file:$root/examples/gb200/nvls-fused-ag-rs/gb200-nvlink-bytes.config" \
        --export=sqlite --stats=false -o counters ./bench "$n" 4 2>&1 | tee profile.log
    MBARRIER_CTAS="$ctas" python3 "$here/../05-design/warp-control/report.py" counters.sqlite "$n" "$layout" | tee -a summary.txt
fi
echo 0 >exit.rc
zip -q "${ARCHIVE_DIR:-$root}/$name.zip" *.csv *.txt *.log exit.rc
echo "Saved $name.zip"
