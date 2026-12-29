#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^(gb200|h800)$ && $2 =~ ^(build|gpu|post)$ ]]
[[ ${EXPECTED_BRIDGE_SHA:?} =~ ^[0-9a-f]{40}$ ]]
here=$(cd "$(dirname "$0")" && pwd -P)
device=$1
phase=$2
base=$(cd "$3" && pwd -P)
if [[ $phase == build ]]; then mkdir "$4"; fi
cd "$4"
run=$(pwd -P)
[[ $run != *" "* && $base != *" "* ]]
echo "STAGE $device $phase $run $(date -Is)"
trap 'rc=$?; echo "$rc" > "$phase.rc"; echo "$phase EXIT $rc $(date -Is)"' EXIT
export PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=EAGER
export CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_MULTIMEM_SPECIALIZE=1 NCCL_DEBUG=WARN
dir="$run/u8"
export LD_LIBRARY_PATH="$dir:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
unset LD_PRELOAD CUDA_INJECTION64_PATH CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC NCCL_ALGO NCCL_PROTO
verify() {
    grep -Fxq "$device" device.txt
    grep -Fxq "$EXPECTED_BRIDGE_SHA" expected-bridge.txt
    (cd "$here" && sha256sum --quiet -c "$run/sources.sha256")
    sha256sum --quiet -c build.sha256 patched.sha256 sdk.sha256
}
measure() {
    if [[ $device == h800 ]]; then
        (cd "$base/bridge" && uv run --no-sync python "$here/measure.py" "$phase" "$run")
    else
        python3 "$here/measure.py" "$phase" "$run"
    fi
}
if [[ $phase == gpu ]]; then
    verify
    nvcc --version | cmp - toolkit.log
    nvidia-smi -q > inventory.txt
    command -v nvdisasm
    ldd u8/latency > linked-gpu.txt
    grep -F "libnccl.so.2 => $dir/libnccl.so.2 " linked-gpu.txt
    measure 2>&1 | tee measure.log
    verify
    sha256sum */{flag.csv,events.csv,plan.txt,run.log} status.txt > capture.sha256
    exit 0
elif [[ $phase == post ]]; then
    verify
    sha256sum --quiet -c capture.sha256
    measure
    verify
    sha256sum --quiet -c capture.sha256 contents.sha256
    wc -c ./*.zip
    sha256sum ./*.zip
    exit 0
fi

echo "$device" > device.txt
echo "$EXPECTED_BRIDGE_SHA" > expected-bridge.txt
nvcc --version > toolkit.log
(
    cd "$here"
    sha256sum common.sh "$device.sh" kernel.patch kernel.cuh placeholder.cu tool.cu inject.cu edge.cuh nvbit.sh \
        measure.py ../flag-fence/{probe.patch,measure.py} ../unroll/{probe.patch,inputs.sha256,sweep.py} \
        ../{latency.cu,t50.py,response.py,analyze.py}
) > sources.sha256
if [[ $device == gb200 ]]; then
    build="$base/sdk/build-bitmap-probe"
    arch=sm_100
    dev_flags=(-gencode=arch=compute_100a,code=sm_100a -DNCCL_PERSISTENT_FP8)
    host_flags=(-DBITMAP_GB200)
    cmp "$base/toolkit.log" toolkit.log
    grep -Fx 12df1a11afad322be5a204a2db890161cbf8131d "$base/nccl.txt" > nccl.txt
    (cd "$base" && sha256sum -c build.sha256)
else
    build="$base/sdk/build-sm_90-bitmap-probe"
    arch=sm_90
    dev_flags=(-gencode=arch=compute_90,code=sm_90)
    host_flags=()
    cp "$base/repositories.txt" .
    (cd "$base" && sha256sum -c sdk.sha256 extensions.sha256)
fi
archive="$build/lib/libnccl_static.a"
sha256sum "$archive" "$build/lib/libnccl.so.2" "$build/include/nccl.h" > sdk.sha256
mkdir u8 keep
trap 'tail -45 nvbit.log' ERR
bash "$here/nvbit.sh" "$arch" > nvbit.log 2>&1
trap - ERR

# Same private NCCL -dw object as flag-fence. Only the control executable changes.
cp -R "$base/sdk/src" src
cp -L "$here/../latency.cu" .
sha256sum -c "$here/../unroll/inputs.sha256"
patch --batch --fuzz=0 -p1 < "$here/../unroll/probe.patch"
echo "119e3c8f127332dfb681238b63f756978cb5f9833ed6005678a0d7f2a802f0c2  src/device/symmetric/search_control.cuh" | sha256sum -c -
patch --batch --fuzz=0 -p1 < "$here/../flag-fence/probe.patch"
echo "c2e699a7d22d1867084df0adeaf3a145e8d3a1b01e7a088102702a141f034a89  latency.cu" | sha256sum -c -
patch --batch --fuzz=0 -p1 < "$here/kernel.patch"
sha256sum latency.cu src/device/{persistent_multimem_ag_rs.cu,bitmap_warp.cuh,symmetric/{primitives,reduce_scatter,search_control}.cuh} > patched.sha256
object=persistent_multimem_ag_rs.cu.o
ar t "$archive" > archive-members.txt
[[ $(grep -Fxc "$object" archive-members.txt) == 1 ]]
cp "$archive" common.a
ar d common.a "$object"
trap 'tail -50 build.log' ERR
(
    cd src/device
    nvcc -std=c++17 -ccbin g++ --expt-extended-lambda -Xptxas -maxrregcount=128 -Xfatbin -compress-all \
        -I. -I.. -I"$build/include" -I../include -I../include/plugin \
        --compiler-options "-fPIC -fvisibility=hidden" -DNCCL_OS_LINUX \
        -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER \
        "${dev_flags[@]}" -DNCCL_MULTIMEM_BF16_PLAN -DNCCL_MULTIMEM_BITMAP_PROBE -DBITMAP_UNROLL=8 \
        -Xptxas -v -dw persistent_multimem_ag_rs.cu -o "$dir/$object"
    cd "$run"
    g++ -shared -Wl,--no-as-needed -Wl,-soname,libnccl.so.2 -o "$dir/libnccl.so.2" \
        "$dir/$object" -Wl,--whole-archive common.a -Wl,--no-whole-archive \
        -L"$CUDA_HOME/lib64" -lcudart_static -lpthread -lrt -ldl -Wl,--version-script=src/libnccl.map
    ln -s libnccl.so.2 "$dir/libnccl.so"
    nvcc -std=c++17 -O3 -arch="$arch" -c "$here/placeholder.cu" -o placeholder.o
    nvcc -std=c++17 -O3 -arch="$arch" "${host_flags[@]}" --cudart=shared -DBITMAP_GPUS=4 \
        --keep --keep-dir keep -DBITMAP_UNROLL=8 -I"$here" -I"$build/include" -Isrc/include latency.cu placeholder.o \
        -L"$dir" -Xlinker -rpath -Xlinker "$dir" -lnccl -L"$CUDA_HOME/lib64/stubs" -lcuda -ldl -o "$dir/latency"
) > build.log 2>&1
trap - ERR
ldd u8/latency > linked.txt
grep -F "libnccl.so.2 => $dir/libnccl.so.2 " linked.txt
nm -D u8/latency | grep cuStreamWriteValue32_v2 > api.txt
cuobjdump --dump-sass u8/latency > latency.sass
cuobjdump --dump-sass placeholder.o > placeholder.sass
grep -F 'Function : pausePlaceholder' placeholder.sass
grep -F 'independentFlag' latency.sass
cat keep/*.ptx > latency.ptx
sha256sum u8/{latency,libnccl.so.2} pause.so placeholder.o *.sass latency.ptx nvbit.txt > build.sha256
verify
