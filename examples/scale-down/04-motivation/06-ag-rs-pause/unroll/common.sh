#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
[[ $# == 4 ]] || { echo "Usage: common.sh DEVICE PHASE SDK_PARENT RUN" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd -P)
device=$1
phase=$2
base=$(cd "$3" && pwd -P)
sdk="$base/sdk"
case "$device" in
    gb200)
        build="$sdk/build-bitmap-probe"
        device_flags=(-gencode=arch=compute_100a,code=sm_100a -DNCCL_PERSISTENT_FP8)
        host_flags=(-arch=sm_100 -DBITMAP_GB200)
        config="$here/../gb200.config"
        ;;
    h800)
        build="$sdk/build-sm_90-bitmap-probe"
        device_flags=(-gencode=arch=compute_90,code=sm_90)
        host_flags=(-arch=sm_90)
        config="$here/../../../05-design/nccl-persistent-search/h800-bitmap/t50.config"
        ;;
    *) exit 2 ;;
esac
[[ $phase =~ ^(build|gpu|post)$ ]] || exit 2
if [[ $phase == build ]]; then
    mkdir -p "$(dirname "$4")"
    mkdir "$4"
fi
cd "$4"
run=$PWD
[[ $run != *" "* && $base != *" "* ]]
exec > >(tee -a "$run/$phase.log") 2>&1
trap 'rc=$?; echo "$rc" > "$phase.rc"; date -Is; echo "$phase EXIT $rc"' EXIT
echo "$$" > "$phase.pid"
echo "START $device $phase $run $(date -Is)"
export PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=EAGER
export CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_MULTIMEM_SPECIALIZE=1 NCCL_DEBUG=WARN
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
unset LD_PRELOAD CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC NCCL_ALGO NCCL_PROTO
verify() {
    grep -Fxq "$device" device.txt
    sha256sum --quiet -c sources.sha256 build.sha256 sdk.sha256 patched.sha256
}
sweep() {
    if [[ $device == h800 ]]; then
        (cd "$base/bridge" && uv run --no-sync python "$here/sweep.py" "$phase" "$run" "$config")
    else
        python3 "$here/sweep.py" "$phase" "$run" "$config"
    fi
}
if [[ $phase == gpu ]]; then
    verify
    nvcc --version | cmp - toolkit.log
    nvidia-smi -q > inventory.txt
    nsys --version | tee nsys.txt
    sweep
    verify
    sha256sum *.csv evidence.sha256 > capture.sha256
    exit 0
fi
if [[ $phase == post ]]; then
    verify
    sha256sum --quiet -c capture.sha256
    sha256sum --quiet -c evidence.sha256
    nsys --version | cmp - nsys.txt
    sweep
    verify
    sha256sum --quiet -c capture.sha256
    sha256sum --quiet -c evidence.sha256
    sha256sum *.csv *.md > results.sha256
    tar czf results.tar.gz *.md *.csv *.sha256 *.txt toolkit.log u?/{linked.txt,build.log} \
        */u*-c*/{plan.txt,run.log,events.csv}
    sha256sum results.tar.gz | tee results.tar.gz.sha256
    wc -c results.tar.gz
    echo "Complete: $run/results.tar.gz"
    exit 0
fi
echo "$device" > device.txt
archive="$build/lib/libnccl_static.a"
sha256sum "$here"/{common.sh,probe.patch,inputs.sha256,unroll.cuh,sweep.py} "$config" \
    "$here"/../{latency.cu,analyze.py,t50.py,response.py} device.txt > sources.sha256
nvcc --version > toolkit.log
if [[ $device == gb200 ]]; then
    cmp "$base/toolkit.log" toolkit.log
    grep -Fx 12df1a11afad322be5a204a2db890161cbf8131d "$base/nccl.txt" > nccl.txt
    (cd "$base" && sha256sum -c build.sha256)
else
    cp "$base/repositories.txt" repositories.txt
    (cd "$base" && sha256sum -c sdk.sha256 extensions.sha256)
fi
sha256sum "$archive" "$build/lib/libnccl.so.2" "$build/include/nccl.h" > sdk.sha256
# The persistent TU uses -dw. All remaining objects, including device_glue.o,
# come from the prior four-GPU SDK. No edits or rebuilds in the original tree.
cp -R "$sdk/src" src
cp -L "$here/../latency.cu" .
sha256sum -c "$here/inputs.sha256"
patch --batch --fuzz=0 -p1 < "$here/probe.patch"
sha256sum latency.cu src/device/{persistent_multimem_ag_rs.cu,bitmap_warp.cuh,symmetric/{primitives,reduce_scatter}.cuh} > patched.sha256
object=persistent_multimem_ag_rs.cu.o
ar t "$archive" > archive-members.txt
[[ $(grep -Fxc "$object" archive-members.txt) == 1 ]]
cp "$archive" common.a
ar d common.a "$object"
if ar t common.a | grep -Fx "$object"; then exit 2; fi
for u in 8 1 4 2; do
    echo "BUILD U=$u $(date -Is)"
    dir="$run/u$u"
    mkdir "$dir"
    trap 'tail -50 "$dir/build.log"' ERR
    (
        set -e
        cd src/device
        nvcc -std=c++17 -ccbin g++ --expt-extended-lambda -Xptxas -maxrregcount=128 -Xfatbin -compress-all \
            -I. -I.. -I"$build/include" -I../include -I../include/plugin \
            --compiler-options "-fPIC -fvisibility=hidden" -DNCCL_OS_LINUX \
            -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER \
            "${device_flags[@]}" -DNCCL_MULTIMEM_BF16_PLAN \
            -DNCCL_MULTIMEM_BITMAP_PROBE -DBITMAP_UNROLL="$u" -Xptxas -v -dw \
            persistent_multimem_ag_rs.cu -o "$dir/$object"
        cd "$run"
        g++ -shared -Wl,--no-as-needed -Wl,-soname,libnccl.so.2 -o "$dir/libnccl.so.2" \
            "$dir/$object" -Wl,--whole-archive common.a -Wl,--no-whole-archive \
            -L"$CUDA_HOME/lib64" -lcudart_static -lpthread -lrt -ldl -Wl,--version-script=src/libnccl.map
        ln -s libnccl.so.2 "$dir/libnccl.so"
        nvcc -std=c++17 -O3 "${host_flags[@]}" --cudart=shared -DBITMAP_GPUS=4 \
            -DBITMAP_UNROLL="$u" -I"$here" -I"$build/include" -Isrc/include latency.cu \
            -L"$dir" -Xlinker -rpath -Xlinker "$dir" -lnccl -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$dir/latency"
        LD_LIBRARY_PATH="$dir:$LD_LIBRARY_PATH" ldd "$dir/latency" > "$dir/linked.txt"
        grep -F "libnccl.so.2 => $dir/libnccl.so.2 " "$dir/linked.txt"
    ) > "$dir/build.log" 2>&1
    trap - ERR
    test -x "$dir/latency"
    grep -F "libnccl.so.2 => $dir/libnccl.so.2 " "$dir/linked.txt"
done
sha256sum u?/{latency,libnccl.so.2} > build.sha256
verify
