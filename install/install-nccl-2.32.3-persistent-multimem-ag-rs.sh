#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

tag=v2.32.3-1
pin=12df1a11afad322be5a204a2db890161cbf8131d
name=nccl-2.32.3-persistent-multimem-ag-rs
kernel=ncclSymkDevKernel_Persistent_Multimem_Kernel
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
patches=("$script_dir/patches/$name.patch")
# The full patch includes launch alignment and the graph checks. The V4/V5
# library suffix still identifies the RS pause site for existing consumers.
rs_pause_position=
fake_comm=false
legacy_launch=false
mbarrier=false
dest=
suffix=
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
jobs="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 16)"
arch=auto
mode=build
test_mode=
proxy_dir=
test_args=()

die() {
    echo "ERROR: $*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Build current persistent NCCL 2.32.3 with aligned launches and BF16 HBM plans.
  --arch auto|sm_100|sm_90  Default auto: 9.0 -> sm_90, 10.0 -> sm_100 (SM100a queue)
                            Set explicitly on CPU build nodes or mixed GPU hosts.
  --rs-pause-position before-stg|after-stg
                          before-stg (default, v4-wait ABI) or after-stg (-v5-after-stg checkout)
  --fake-comm             V6 benchmark only, implies after-stg. No AG input load or RS result store.
  --legacy-launch         Compatibility option. Prefer the -v4.sh installer for the original launch.
  --qwen03               Use a separate checkout with the -qwen03 suffix
  --mbarrier             Separate -mbarrier build for Qwen 09 (8+8, 6+6 or 4+4 warp loads, no pause or QoS)
  --dest DIR              Independent checkout, default nccl/nccl-2.32.3-persistent-multimem-ag-rs
  --cuda-home DIR         Default CUDA_HOME or /usr/local/cuda
  --jobs N                Number of make jobs
  --ce-proxy-dir DIR      CE companion output (sm_90 default: BUILD/ce-proxy)
  --patch-only            Validate the source pin and apply the patch without CUDA
  --check-only            Verify a previously built checkout, no patch or library rebuild
  --host-test             Compile the example and test API symbols without a GPU
  --smoke-test 2|4        Check results on this many visible NVLink GPUs
  --graph-test 2|4        Capture one HBM plan and verify three replays per case

Optional smoke test filters:
  --warp-specialization AG RS   Use 8 or 16 (also 6+6 with the mbarrier build) total warps with --ctas 1|2|4 and rs-ag
  --order rs-ag|ag-rs|both  Default rs-ag
  --ctas 1|2|4|6|8        Default all, shared by RS and AG
  --ag-type TYPE          Default bf16
  --rs-type TYPE          Default all supported types
  --op sum|avg|min|max    Default all, min/max require bf16 or f16
  --trace-csv FILE        Save per-CTA globaltimer intervals and SM IDs (new file)
TYPE: bf16, f16, f32, f8e4m3, f8e5m2. FP8 reduction requires SM100a.
EOF
}

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --qwen03) suffix=-qwen03 ;;
        --mbarrier) mbarrier=true ;;
        --fake-comm) fake_comm=true ;;
        --legacy-launch) legacy_launch=true ;;
        --rs-pause-position) rs_pause_position=${2:?Expected before-stg or after-stg}; shift ;;
        --ce-proxy-dir) proxy_dir="${2:?Expected proxy directory}"; shift ;;
        --check-only|--patch-only)
            [[ "$mode" == build ]] || die "choose only one build mode"
            mode=${1#--}
            ;;
        --warp-specialization)
            if [[ ! "${2:-}" =~ ^([1-9]|1[0-5])$ || ! "${3:-}" =~ ^([1-9]|1[0-5])$ ]] || (( $2 + $3 != 8 && $2 + $3 != 16 && ($2 != 6 || $3 != 6) )); then
                die "expected positive AG and RS warp counts summing to 8 or 16 (also 6+6 with the mbarrier build)"
            fi
            export NCCL_MULTIMEM_SMOKE_SPLIT=1 NCCL_MULTIMEM_SMOKE_AG_WARPS="$2" NCCL_MULTIMEM_SMOKE_RS_WARPS="$3"
            shift 2
            ;;
        --host-test)
            [[ -z "$test_mode" ]] || die "choose only one test mode"
            test_mode=--host-only
            ;;
        --arch|--dest|--cuda-home|--jobs|--graph-test|--smoke-test|--ctas|--order|--ag-type|--rs-type|--op|--trace-csv)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --arch) arch=$2 ;;
                --dest) dest=$2 ;;
                --cuda-home) cuda_home=$2 ;;
                --jobs) jobs=$2 ;;
                --graph-test|--smoke-test)
                    [[ -z "$test_mode" && "$2" =~ ^(2|4)$ ]] || die "choose one --graph-test or --smoke-test 2 or 4"
                    test_mode=$2
                    if [[ "$1" == --graph-test ]]; then export NCCL_MULTIMEM_SMOKE_GRAPH=1; fi
                    ;;
                *)
                    case "$1:$2" in
                        --ctas:1|--ctas:2|--ctas:4|--ctas:6|--ctas:8|--order:rs-ag|--order:ag-rs|--order:both|--op:sum|--op:avg|--op:min|--op:max|--trace-csv:*) ;;
                        --ag-type:*|--rs-type:*)
                            [[ "$2" =~ ^(bf16|f16|f32|f8e4m3|f8e5m2)$ ]] || die "unsupported type $2"
                            ;;
                        *) die "invalid $1 value: $2" ;;
                    esac
                    test_args+=("$1" "$2")
                    ;;
            esac
            shift
            ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done

if ! $mbarrier && [[ ${NCCL_MULTIMEM_SMOKE_AG_WARPS:-} == 6 && ${NCCL_MULTIMEM_SMOKE_RS_WARPS:-} == 6 ]]; then
    die "6+6 requires the --mbarrier build"
fi

detect_arch() {
    local caps cap selected="" id
    local -a ids
    local hint="Specify --arch sm_90 or --arch sm_100."
    command -v nvidia-smi >/dev/null || die "nvidia-smi not found. $hint"
    # nvidia-smi does not apply CUDA_VISIBLE_DEVICES itself.
    if [[ -n ${CUDA_VISIBLE_DEVICES+x} ]]; then
        [[ $CUDA_VISIBLE_DEVICES =~ ^[^,]+(,[^,]+)*$ ]] || die "No valid visible GPU list. $hint"
        IFS=, read -ra ids <<< "$CUDA_VISIBLE_DEVICES"
        caps=$(for id in "${ids[@]}"; do
            nvidia-smi --id="$id" --query-gpu=compute_cap --format=csv,noheader || exit 1
        done) || die "Cannot query CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES. $hint"
    else
        caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader) || die "Cannot query GPUs. $hint"
    fi
    while read -r cap; do
        [[ -n $cap ]] || die "No visible GPU. $hint"
        [[ -z $selected || $selected == "$cap" ]] || die "Mixed compute capabilities ($selected, $cap). $hint"
        selected=$cap
    done <<< "$caps"
    case "$selected" in
        9.0) echo sm_90 ;;
        10.0) echo sm_100 ;;
        *) die "Unsupported compute capability: $selected (expected 9.0 or 10.0)" ;;
    esac
}

if [[ $arch == auto && $mode != patch-only ]]; then
    arch=$(detect_arch)
fi
case "$arch" in
    auto) ;; # Patch-only does not require a GPU or a CUDA toolkit.
    sm_100)
        build=build
        pair_arch=sm_100a
        pair_flags="-gencode=arch=compute_100a,code=sm_100a -DNCCL_PERSISTENT_FP8"
        ;;
    sm_90)
        build=build-sm_90
        pair_arch=sm_90
        pair_flags="-gencode=arch=compute_90,code=sm_90"
        [[ " ${test_args[*]-} " != *" --rs-type f8"* ]] || die "FP8 RS requires SM100a"
        ;;
    *) die "--arch must be auto, sm_100 or sm_90" ;;
esac
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be positive"
[[ "$mode" != patch-only || -z "$test_mode" ]] || die "cannot test with --patch-only"
[[ ${#test_args[@]} == 0 || "$test_mode" =~ ^(2|4)$ ]] || die "smoke filters require --smoke-test or --graph-test"
if $fake_comm; then
    [[ ${rs_pause_position:-after-stg} == after-stg ]] || die "--fake-comm requires --rs-pause-position after-stg"
    [[ ! $test_mode =~ ^(2|4)$ ]] || die "V6 has synthetic outputs. Use 05-fake-comm-influence-on-kernels instead"
    rs_pause_position=after-stg
fi
rs_pause_position=${rs_pause_position:-before-stg}
case $rs_pause_position in
    before-stg) version=v4-wait ;;
    after-stg)
        version=v5-after-stg
        patches+=("$script_dir/patches/$name-$version.patch")
        if $fake_comm; then
            version=v6-fake
            patches+=("$script_dir/patches/$name-$version.patch")
        fi
        suffix="-$version$suffix"
        ;;
    *) die "Expected --rs-pause-position before-stg|after-stg" ;;
esac
if $legacy_launch; then
    patches[0]="$script_dir/patches/$name-v4.patch"
    suffix+="-legacy-launch"
elif ! $fake_comm; then
    pair_flags+=" -DNCCL_MULTIMEM_BF16_PLAN"
fi
if $mbarrier; then
    [[ -z $suffix ]] || die "--mbarrier requires the default aligned v4-wait build without --qwen03"
    patches+=("$script_dir/patches/$name-mbarrier.patch")
    suffix=-mbarrier
    if [[ $test_mode =~ ^(2|4)$ ]]; then
        [[ ${NCCL_MULTIMEM_SMOKE_AG_WARPS:-} =~ ^(4|6|8)$ && ${NCCL_MULTIMEM_SMOKE_RS_WARPS:-} == "$NCCL_MULTIMEM_SMOKE_AG_WARPS" ]] ||
            die "--mbarrier tests require --warp-specialization 8 8, 6 6 or 4 4"
        export NCCL_MULTIMEM_MBARRIER=1 NCCL_MULTIMEM_SMOKE_COMM_FIRST=1
    fi
fi
dest=${dest:-"$script_dir/../nccl/$name$suffix"}
for patch in "${patches[@]}"; do [[ -f "$patch" ]] || die "missing $patch"; done
echo "=== Persistent NCCL $version rs_pause_position=$rs_pause_position legacy_launch=$legacy_launch"
if [[ "$mode" != patch-only ]]; then
    echo "=== NCCL arch=$arch persistent=$pair_arch build=$build"
    [[ -x "$cuda_home/bin/cuobjdump" && -x "$cuda_home/bin/nvcc" ]] || die "set --cuda-home to a CUDA toolkit"
    cuda_home="$(cd -- "$cuda_home" && pwd)"
fi
if [[ ! -e "$dest" ]]; then
    [[ "$mode" != check-only ]] || die "missing checkout $dest"
    mkdir -p "$(dirname -- "$dest")"
    git clone --branch "$tag" --depth 1 https://github.com/NVIDIA/nccl.git "$dest"
fi
dest="$(cd -- "$dest" && pwd)"
[[ -e "$dest/.git" ]] || die "expected an NCCL checkout at $dest"
[[ "$(git -C "$dest" rev-parse --verify HEAD)" == "$pin" ]] || die "expected $tag ($pin)"
# Feed one patch stream so git checks and reverses the V5 and V6 deltas
# in memory, including files touched by both patches.
apply_persistent_patch() {
    cat "${patches[@]}" | git -C "$dest" apply "$@" -
}
if apply_persistent_patch --reverse --check 2>/dev/null; then
    echo "=== Persistent patch already present"
elif [[ "$mode" == check-only ]]; then
    die "missing $version patch in $dest"
else
    [[ -z "$(git -C "$dest" status --porcelain -- src makefiles)" ]] ||
        die "other patches or local changes in $dest. Preserve it and choose a fresh --dest"
    apply_persistent_patch --check || die "patch does not apply to $dest"
    apply_persistent_patch
fi
echo "=== $name at $pin ($dest)"
if [[ "$mode" == patch-only ]]; then exit 0; fi

if [[ ${NCCL_PLAN_TAIL_DIAGNOSTIC:-0} == 1 ]]; then
    build="$build-tail"
    pair_flags+=" -DNCCL_PLAN_TAIL_DIAGNOSTIC"
fi
build_dir="$dest/$build"
lib="$build_dir/lib/libnccl.so"
log="$dest/$build-persistent.log"
if [[ "$mode" == build ]]; then
    if ! make -C "$dest" -j"$jobs" src.build CUDA_HOME="$cuda_home" BUILDDIR="$build_dir" \
        NVCC_GENCODE="-gencode=arch=compute_${arch#sm_},code=$arch" \
        PERSISTENT_GENCODE="$pair_flags" >"$log" 2>&1; then
        tail -n 40 "$log" >&2
        die "NCCL build failed, see $log"
    fi
fi
[[ -f "$lib" ]] || die "missing $lib"
grep -aqF "NCCL version 2.32.3-persistent-multimem-ag-rs-$version+cuda" "$lib" || die "expected $version in $lib"
if LC_ALL=C grep -aqF NCCL_MULTIMEM_PDL "$lib"; then
    if $legacy_launch; then die "expected pre-alignment library in $lib"; fi
elif ! $legacy_launch; then
    die "missing aligned persistent launch in $lib. Rebuild in a fresh --dest"
fi
exports="$(nm -D --defined-only "$lib")"
for symbol in ncclMultimem{MaxSplitCtas,SetImportedFd,CeAllGather,QueueSize,Check,Start,StartEx,StartWarp,PlanRecordWarp,QosAddress,Submit,Wait,Query,Trace,Stop,PlanCreate,PlanLaunch,PlanDestroy,PlanEntrySize,PlanRecord,PlanRecordFirst}; do
    grep -qw "$symbol" <<<"$exports" || die "missing $symbol in $lib"
done
resources="$("$cuda_home/bin/cuobjdump" --dump-resource-usage --gpu-architecture "$pair_arch" "$lib")"
if ! $legacy_launch && ! $fake_comm; then
    [[ $(grep -c 'Function .*Persistent_Multimem_Plan_BF16' <<<"$resources") -ge 3 ]] ||
        die "missing BF16 AG/RS specializations in $lib"
fi
kernels=("$kernel" "${kernel}_warp_specialization" ncclSymkDevKernel_Persistent_Multimem_Plan)
if $mbarrier; then
    grep -qw ncclMultimemSupportsWarpPair <<<"$exports" || die "missing warp pair support in $lib"
    grep -qw ncclMultimemWarpMbarrier <<<"$exports" || die "missing mbarrier support in $lib"
    kernels+=("${kernel}_warp_mbarrier")
fi
for kernel in "${kernels[@]}"; do
    info="$(awk -v fn="$kernel" '$1 == "Function" {show = $2 == fn ":"} show && /REG:/ {print; exit}' <<<"$resources")"
    [[ -n "$info" ]] || die "missing $pair_arch kernel $kernel"
    echo "$kernel $info"
done
echo "Library: $lib"
if [[ "$mode" == build && "$arch" == sm_90 && -z "$proxy_dir" && $fake_comm == false ]]; then
    proxy_dir="$build_dir/ce-proxy"
fi
if [[ -n $proxy_dir ]]; then
    CUDA_HOME="$cuda_home" NCCL_PREFIX="$build_dir" bash "$script_dir/build-persistent-ce-proxy.sh" "$proxy_dir"
fi
if [[ -n "$test_mode" ]]; then
    if ! $legacy_launch; then
        "$cuda_home/bin/nvcc" -std=c++17 -I"$dest/src/include" "$script_dir/check-persistent-launch.cc" \
            -o "$build_dir/check-persistent-launch"
        "$build_dir/check-persistent-launch"
    fi
    example="$dest/docs/examples/06_device_api/07_persistent_multimem_ag_rs/c/main.cu"
    binary="$build_dir/persistent-ag-rs-smoke"
    "$cuda_home/bin/nvcc" -std=c++17 $pair_flags -I"$build_dir/include" "$example" \
        -L"$build_dir/lib" -Xlinker -rpath -Xlinker "$build_dir/lib" -lnccl -o "$binary"
    LD_LIBRARY_PATH="$build_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$binary" "$test_mode" ${test_args[@]+"${test_args[@]}"}
fi
