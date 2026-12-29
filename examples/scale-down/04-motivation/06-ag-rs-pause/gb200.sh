#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
install="$here/../../../../install"
[[ ! -d "$here/install" ]] || install="$here/install"
name=nccl-2.32.3-persistent-multimem-ag-rs-search
if [[ $# != 2 || ! $1 =~ ^(all|build|device|capture|post)$ ]]; then
    echo "Usage: bash gb200.sh all|build|device|capture|post RUN_DIR" >&2
    exit 2
fi
phase=$1
if [[ $phase == build || $phase == all ]]; then
    mkdir -p "$(dirname "$2")"
    mkdir "$2"
fi
cd "$2"
run=$PWD
[[ $run != *" "* ]] || { echo "Use a run path without spaces" >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
unset LD_PRELOAD CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC NCCL_ALGO NCCL_PROTO
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_MULTIMEM_SPECIALIZE=1 NCCL_DEBUG=WARN
sdk="$run/sdk/build-bitmap-probe"
sources=("$here"/{gb200.sh,latency.cu,gb200.config,t50.py,analyze.py,response.py}
         "$install/install-$name.sh" "$install/patches/$name.patch" "$install/check-persistent-search.cu")
python3 -c 'import sys; assert sys.version_info >= (3,10)'
if [[ $phase != post ]]; then
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$sdk/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi
if [[ $phase == build || $phase == all ]]; then
    sha256sum "${sources[@]}" > sources.sha256
    nvcc --version | tee toolkit.log
    if [[ -f "$here/nccl.bundle" ]]; then
        git clone -b v2.32.3-1 "$here/nccl.bundle" sdk
    elif [[ -n ${NCCL_SOURCE:-} ]]; then
        git clone --no-hardlinks -b v2.32.3-1 "$NCCL_SOURCE" sdk
    fi
    bash "$install/install-$name.sh" --dest "$run/sdk" --arch sm_100 --bitmap-probe \
        --host-test --jobs "${JOBS:-8}" 2>&1 | tee build.log
    nvcc -std=c++17 -O3 -arch=sm_100 --cudart=shared -DBITMAP_GPUS=4 -DBITMAP_GB200 \
        -I"$sdk/include" -I"$run/sdk/src/include" "$here/latency.cu" -L"$sdk/lib" \
        -Xlinker -rpath -Xlinker "$sdk/lib" -lnccl -L"$CUDA_HOME/lib64/stubs" -lcuda -o latency
    git -C sdk rev-parse HEAD > nccl.txt
    echo 'red 4' > experiment.txt
    sha256sum latency sdk/build-bitmap-probe/lib/libnccl.so.2 experiment.txt > build.sha256
    [[ $phase != build ]] || exit 0
fi
sha256sum -c sources.sha256 build.sha256
if [[ $phase != post ]]; then
    ldd ./latency | tee "linked-$phase.txt"
    [[ $(realpath "$(awk '/libnccl.so.2 =>/ {print $3}' "linked-$phase.txt")") == "$(realpath "$sdk/lib/libnccl.so.2")" ]]
    nvidia-smi -q > "inventory-$phase.txt"
fi
if [[ $phase == device || $phase == all ]]; then
    for c in 1 2 3 4; do
        mkdir "cta$c"
        ./latency --red "$run/cta$c" "$c" -1 2>&1 | tee "cta$c/device.log"
        grep -Fxq BITMAP_OUTPUTS_VERIFIED "cta$c/device.log"
    done
    sha256sum cta?/{events.csv,flag.csv,device.log} > device.sha256
    python3 "$here/response.py" "$run" --device
    [[ $phase != device ]] || exit 0
fi
sha256sum -c device.sha256
if [[ $phase != post ]]; then
    nsys --version | tee nsys.txt
    for c in 1 2 3 4; do
        for rep in 0 1 2 3; do
            dir="$run/cta$c/p$rep"
            mkdir "$dir"
            nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-event-trace=false \
                --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
                --gpu-metrics-devices=cuda-visible --gpu-metrics-set="file:$here/gb200.config" \
                --gpu-metrics-frequency=200000 --output="$dir/metrics" --export=none --stats=false \
                "$run/latency" --red "$dir" "$c" "$rep" 2>&1 | tee "$dir/profile.log"
            test -s "$dir/metrics.nsys-rep"
            grep -Fxq BITMAP_OUTPUTS_VERIFIED "$dir/profile.log"
        done
    done
    sha256sum cta?/p?/{*.csv,*.nsys-rep,profile.log} > capture.sha256
    [[ $phase != capture ]] || exit 0
fi
sha256sum --quiet -c capture.sha256
for report in cta?/p?/metrics.nsys-rep; do
    nsys export --type sqlite --force-overwrite=true --output "${report%.nsys-rep}.sqlite" \
        --tables='^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$,^GPU_METRICS$,^TARGET_INFO_GPU_METRICS$,^TARGET_INFO_GPU$' "$report"
done
python3 "$here/t50.py" "$run"
python3 "$here/response.py" "$run"
sha256sum --quiet -c sources.sha256 build.sha256 capture.sha256 device.sha256
sha256sum *.csv *.md > results.sha256
tar czf results.tar.gz *.csv *.md *.sha256 *.txt *.log cta?/{*.csv,*.log} cta?/p?/{*.csv,profile.log}
echo "Complete: $run/results.tar.gz"
