#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
[[ $# == 3 && $3 =~ ^[0-9a-f]{40}$ ]] || { echo "Usage: gb200.sh BASE NEW_RUN BRIDGE_SHA" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd -P)
base=$(cd "$1" && pwd -P)
build="$base/sdk/build-bitmap-probe"
mkdir "$2"
cd "$2"
run=$(pwd -P)
[[ $run != *" "* && $base != *" "* ]]
trap 'rc=$?; echo "$rc" > exit.rc; echo "EXIT $rc $(date -Is)"' EXIT
echo "$$" > run.pid
echo "$3" > expected-bridge.txt
echo "BUILD $run $(date -Is)"
export PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=EAGER
export CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_MULTIMEM_SPECIALIZE=1 NCCL_DEBUG=WARN
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
unset LD_PRELOAD CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC NCCL_ALGO NCCL_PROTO
(
    cd "$here"
    sha256sum gb200.sh experiment.cuh probe.patch measure.py ../unroll/{probe.patch,inputs.sha256,sweep.py} \
        ../{gb200.config,latency.cu,t50.py,response.py,analyze.py}
) > sources.sha256
nvcc --version > toolkit.log
cmp "$base/toolkit.log" toolkit.log
grep -Fx 12df1a11afad322be5a204a2db890161cbf8131d "$base/nccl.txt" > nccl.txt
(cd "$base" && sha256sum -c build.sha256)
archive="$build/lib/libnccl_static.a"
sha256sum "$archive" "$build/lib/libnccl.so.2" "$build/include/nccl.h" > sdk.sha256
cp -R "$base/sdk/src" src
cp -L "$here/../latency.cu" .
sha256sum -c "$here/../unroll/inputs.sha256"
patch --batch --fuzz=0 -p1 < "$here/../unroll/probe.patch"
sha256sum -c - <<'PINS'
119e3c8f127332dfb681238b63f756978cb5f9833ed6005678a0d7f2a802f0c2  src/device/symmetric/search_control.cuh
5fcbc66bc674e87bc26fbb359e283f6c7a6094b50aae2eb74a6d01806f8035cf  latency.cu
PINS
patch --batch --fuzz=0 -p1 < "$here/probe.patch"
sha256sum latency.cu src/device/{persistent_multimem_ag_rs.cu,bitmap_warp.cuh,symmetric/{primitives,reduce_scatter,search_control}.cuh} > patched.sha256

# Same standalone -dw TU and shared library as unroll/common.sh, U=8 only.
object=persistent_multimem_ag_rs.cu.o
ar t "$archive" > archive-members.txt
[[ $(grep -Fxc "$object" archive-members.txt) == 1 ]]
cp "$archive" common.a
ar d common.a "$object"
mkdir u8 keep
dir="$run/u8"
trap 'tail -45 build.log' ERR
(
    cd src/device
    nvcc -std=c++17 -ccbin g++ --expt-extended-lambda -Xptxas -maxrregcount=128 -Xfatbin -compress-all \
        -I. -I.. -I"$build/include" -I../include -I../include/plugin \
        --compiler-options "-fPIC -fvisibility=hidden" -DNCCL_OS_LINUX \
        -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER \
        -gencode=arch=compute_100a,code=sm_100a -DNCCL_PERSISTENT_FP8 -DNCCL_MULTIMEM_BF16_PLAN \
        -DNCCL_MULTIMEM_BITMAP_PROBE -DBITMAP_UNROLL=8 -Xptxas -v -dw \
        persistent_multimem_ag_rs.cu -o "$dir/$object"
    cd "$run"
    g++ -shared -Wl,--no-as-needed -Wl,-soname,libnccl.so.2 -o "$dir/libnccl.so.2" \
        "$dir/$object" -Wl,--whole-archive common.a -Wl,--no-whole-archive \
        -L"$CUDA_HOME/lib64" -lcudart_static -lpthread -lrt -ldl -Wl,--version-script=src/libnccl.map
    ln -s libnccl.so.2 "$dir/libnccl.so"
    nvcc -std=c++17 -O3 -arch=sm_100 -DBITMAP_GB200 --cudart=shared -DBITMAP_GPUS=4 \
        --keep --keep-dir keep -DBITMAP_UNROLL=8 -I"$here" -I"$build/include" -Isrc/include latency.cu \
        -L"$dir" -Xlinker -rpath -Xlinker "$dir" -lnccl -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$dir/latency"
) > build.log 2>&1
trap - ERR
export LD_LIBRARY_PATH="$dir:$LD_LIBRARY_PATH"
ldd "$dir/latency" > linked.txt
grep -F "libnccl.so.2 => $dir/libnccl.so.2 " linked.txt
nm -D "$dir/latency" | grep cuStreamWriteValue32 | tee api.txt
grep -q 'cuStreamWriteValue32_v2' api.txt
cuobjdump --dump-sass "$dir/latency" > latency.sass
awk '/Function : / {show=($0 ~ /waitWorkers/)} show' latency.sass > wait.sass
grep -q 'waitWorkers' wait.sass
cat keep/*.ptx > latency.ptx
grep -F 'st.release.sys.global.u32' latency.ptx
grep -F 'st.relaxed.sys.global.u32' latency.ptx
sha256sum u8/{latency,libnccl.so.2} latency.{sass,ptx} > build.sha256
verify() {
    (cd "$here" && sha256sum --quiet -c "$run/sources.sha256")
    sha256sum --quiet -c sdk.sha256 patched.sha256 build.sha256
}
verify
nvidia-smi -q > inventory.txt
nsys --version | tee nsys.txt
echo "GPU $(date -Is)"
python3 "$here/measure.py" run "$run" 2>&1 | tee measure.log
verify
sha256sum */metrics.{nsys-rep,sqlite} > profiles.sha256
files=(*.txt *.log *.csv *.sass *.ptx *.sha256 */{plan.txt,run.log,flag.csv,events.csv} diagnostic/brackets.csv)
sha256sum "${files[@]}" > contents.sha256
zip -q "$run/${run##*/}.zip" contents.sha256 "${files[@]}"
sha256sum --quiet -c contents.sha256
wc -c ./*.zip
sha256sum ./*.zip
