#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^(gb200|h800)$ && $2 =~ ^(build|gpu|post)$ ]]
[[ ${EXPECTED_BRIDGE_SHA:?} =~ ^[0-9a-f]{40}$ ]]
here=$(cd "$(dirname "$0")" && pwd -P)
pause=../../04-motivation/06-ag-rs-pause
device=$1
phase=$2
gpus=${BITMAP_GPUS:-4}
nodes=${BITMAP_NODES:-1}
rank=${BITMAP_NODE:-0}
[[ $gpus =~ ^(2|4|8|16|32|64)$ && $nodes =~ ^[1-9][0-9]?$ && $rank =~ ^(0|[1-9][0-9]?)$ ]]
(( gpus % nodes == 0 && rank < nodes && gpus/nodes <= 8 ))
suffix=
if (( rank )); then suffix="-node$rank"; fi
base=$(cd "$3" && pwd -P)
if [[ $phase == build ]]; then mkdir "$4"; fi
cd "$4"
run=$(pwd -P)
[[ $run != *" "* && $base != *" "* ]]
echo "STAGE $device $phase $run $(date -Is)"
trap 'rc=$?; echo "$rc" > "$phase$suffix.rc"; echo "$phase EXIT $rc $(date -Is)"' EXIT
export PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=EAGER
export CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_MULTIMEM_SPECIALIZE=1 NCCL_DEBUG=WARN
dir="$run/u8"
export LD_LIBRARY_PATH="$dir:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
unset NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_SYM_CTAS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS NCCL_SYM_KERNEL
unset LD_PRELOAD CUDA_INJECTION64_PATH CUDA_LAUNCH_BLOCKING NCCL_PLAN_TAIL_DIAGNOSTIC NCCL_ALGO NCCL_PROTO
verify() {
    grep -Fxq "$device" device.txt
    grep -Fxq "$gpus $nodes" topology.txt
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
    toolkit_rc=0
    if nvcc --version > "toolkit-gpu$suffix.log" && cmp -s toolkit.log "toolkit-gpu$suffix.log"; then
        nvidia-smi -q > "inventory$suffix.txt"
        command -v nvdisasm
        ldd u8/latency > "linked-gpu$suffix.txt"
        grep -F "libnccl.so.2 => $dir/libnccl.so.2 " "linked-gpu$suffix.txt"
    else
        toolkit_rc=1
        echo "Node $rank nvcc differs from the bitmap build. Check CUDA_HOME=$CUDA_HOME on all hosts." >&2
        diff -u toolkit.log "toolkit-gpu$suffix.log" >&2 || true
    fi
    if (( nodes > 1 )); then
        source "$here/../../../../scripts/scale-down/common/launch_barrier.sh"
        scale_down_barrier "$run/.sync/ready" "$rank" "$nodes" "$toolkit_rc" "${BITMAP_SYNC_TIMEOUT:-1800}" "$gpus $nodes" bitmap
    fi
    (( toolkit_rc == 0 )) || exit "$toolkit_rc"
    measure 2>&1 | tee "measure$suffix.log"
    verify
    if (( rank == 0 )); then
        sha256sum */{flag.csv,events.csv,plan.txt,run*.log,return*.txt} status.txt > capture.sha256
    fi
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

echo bitmap-v2 > protocol.txt
echo "$device" > device.txt
echo "$gpus $nodes" > topology.txt
echo "$EXPECTED_BRIDGE_SHA" > expected-bridge.txt
nvcc --version > toolkit.log
(
    cd "$here"
    sha256sum common.sh "$device.sh" bitmap.cu layout.cc matrix.patch matrix.py team.cuh kernel.cuh placeholder.cu tool.cu inject.cu edge.cuh nvbit.sh \
        measure.py "$pause"/flag-fence/{probe.patch,measure.py} "$pause"/unroll/{probe.patch,inputs.sha256,sweep.py} \
        "$pause"/{latency.cu,t50.py,response.py,analyze.py}
) > sources.sha256
if [[ $device == gb200 ]]; then
    if ! cmp -s "$base/toolkit.log" toolkit.log; then
        echo "Shared15 SDK and node 0 have different nvcc versions (CUDA_HOME=$CUDA_HOME)." >&2
        diff -u "$base/toolkit.log" toolkit.log >&2 || true
        if [[ ${BITMAP_AUTO_SDK:-0} != 1 || ! -s $base/toolkit.log || ! -s toolkit.log ]]; then
            echo "Use the SDK's CUDA_HOME or pass --base pointing to an SDK built with this nvcc." >&2
            exit 1
        fi
        # Clone the pinned tag from the old checkout, never reuse or replace its objects.
        echo "Building a fresh Shared15 SDK in $run/shared15 with $(command -v nvcc)"
        NCCL_SOURCE="$base/sdk" bash "$here/$pause/gb200.sh" build "$run/shared15" 2>&1 | tee sdk-build.log
        base="$run/shared15"
    fi
    echo "Using Shared15 SDK at $base" | tee sdk-base.txt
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

# Apply the probe changes to the private copy only.
cp -R "$base/sdk/src" src
# The launcher here owns its AG and RS host code.
device_patch() {
    awk '/^--- / { use=($2 ~ /^a\/src\//) } use' "$1" | patch --batch --fuzz=0 -p1
}
grep '  src/' "$here/$pause/unroll/inputs.sha256" | sha256sum -c -
device_patch "$here/$pause/unroll/probe.patch"
echo "119e3c8f127332dfb681238b63f756978cb5f9833ed6005678a0d7f2a802f0c2  src/device/symmetric/search_control.cuh" | sha256sum -c -
device_patch "$here/$pause/flag-fence/probe.patch"
device_patch "$here/matrix.patch"
sha256sum src/include/multimem_control.h src/enqueue/enqueue.cc src/device/{persistent_multimem_ag_rs.cu,bitmap_warp.cuh,symmetric/{primitives,reduce_scatter,search_control}.cuh} > patched.sha256
object=persistent_multimem_ag_rs.cu.o
ar t "$archive" > archive-members.txt
[[ $(grep -Fxc "$object" archive-members.txt) == 1 ]]
cp "$archive" common.a
ar d common.a "$object"
trap 'tail -50 build.log' ERR
(
    host=(-std=c++17 -O2 -fPIC -fvisibility=hidden -I"$build/include" -Isrc -Isrc/include -Isrc/include/plugin
          -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" -DNCCL_OS_LINUX -DPROFAPI -DNCCL_GIN_PROXY_ENABLE=1
          -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER)
    g++ "${host[@]}" -c "$here/layout.cc" -o layout.o
    extras=(layout.o)
    # Only the 2-GPU GB200 LDMC model exceeds the stock persistent Plan's 8-CTA limit.
    if [[ $device == gb200 && $gpus == 2 ]]; then
        [[ $(grep -Fxc enqueue.o archive-members.txt) == 1 ]]
        ar d common.a enqueue.o
        g++ "${host[@]}" -c src/enqueue/enqueue.cc -o enqueue.o
        extras+=(enqueue.o)
    fi
    cd src/device
    nvcc -std=c++17 -ccbin g++ --expt-extended-lambda -Xptxas -maxrregcount=128 -Xfatbin -compress-all \
        -I. -I.. -I"$build/include" -I../include -I../include/plugin \
        --compiler-options "-fPIC -fvisibility=hidden" -DNCCL_OS_LINUX \
        -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER \
        "${dev_flags[@]}" -DNCCL_MULTIMEM_BF16_PLAN -DNCCL_MULTIMEM_BITMAP_PROBE -DBITMAP_UNROLL=8 \
        -Xptxas -v -dw persistent_multimem_ag_rs.cu -o "$dir/$object"
    cd "$run"
    g++ -shared -Wl,--no-as-needed -Wl,-soname,libnccl.so.2 -o "$dir/libnccl.so.2" \
        "$dir/$object" "${extras[@]}" -Wl,--whole-archive common.a -Wl,--no-whole-archive \
        -L"$CUDA_HOME/lib64" -lcudart_static -lpthread -lrt -ldl -Wl,--version-script=src/libnccl.map
    ln -s libnccl.so.2 "$dir/libnccl.so"
    nvcc -std=c++17 -O3 -arch="$arch" -c "$here/placeholder.cu" -o placeholder.o
    nvcc -std=c++17 -O3 -arch="$arch" "${host_flags[@]}" --cudart=shared -DBITMAP_GPUS="$gpus" \
        -DBITMAP_LOCAL_GPUS="$((gpus/nodes))" --keep --keep-dir keep -DBITMAP_UNROLL=8 \
        -I"$here" -I"$build/include" -Isrc/include "$here/bitmap.cu" placeholder.o \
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
sha256sum u8/{latency,libnccl.so.2} pause.so placeholder.o *.sass latency.ptx nvbit.txt topology.txt protocol.txt toolkit.log > build.sha256
verify
