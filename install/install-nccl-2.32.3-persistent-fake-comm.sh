#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

tag=v2.32.3-1
pin=12df1a11afad322be5a204a2db890161cbf8131d
version=2.32.3-persistent-fake-comm
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
patch="$script_dir/patches/nccl-$version.patch"
dest=
legacy_launch=false
arch=sm_100
cuda_home=${CUDA_HOME:-/usr/local/cuda}
jobs=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 16)
mode=build
host_test=false

die() { echo "ERROR: $*" >&2; exit 1; }

while (( $# )); do
    case "$1" in
        -h|--help)
            cat <<'EOF'
Build NCCL 2.32.3-persistent-fake-comm with aligned launches and BF16 Plans for benchmark 05 only.
Never use for training.
  --arch sm_100|sm_90  GB200 (default, build/) or H800 (build-sm_90/)
  --dest DIR           Independent checkout (default nccl/nccl-2.32.3-persistent-fake-comm)
  --cuda-home DIR      Default CUDA_HOME or /usr/local/cuda
  --jobs N             Number of parallel make jobs
  --patch-only         Apply the standalone patch without CUDA
  --legacy-launch      Reproduce the original generic Plan in a separate checkout
  --check-only         Verify an existing patched checkout and library without rebuilding NCCL
  --host-test          Compile and run the Plan ABI check without a GPU
EOF
            exit 0 ;;
        --patch-only|--check-only)
            [[ $mode == build ]] || die "choose only one build mode"
            mode=${1#--} ;;
        --host-test) host_test=true ;;
        --legacy-launch) legacy_launch=true ;;
        --arch|--dest|--cuda-home|--jobs)
            [[ -n ${2:-} && $2 != --* ]] || die "$1 needs a value"
            case "$1" in
                --arch) arch=$2 ;;
                --dest) dest=$2 ;;
                --cuda-home) cuda_home=$2 ;;
                --jobs) jobs=$2 ;;
            esac
            shift ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
    shift
done

case $arch in
    sm_100) build=build; plan_arch=sm_100a ;;
    sm_90) build=build-sm_90; plan_arch=sm_90 ;;
    *) die "--arch must be sm_100 or sm_90" ;;
esac
[[ $jobs =~ ^[1-9][0-9]*$ ]] || die "--jobs must be positive"
if $legacy_launch; then
    patch="$script_dir/patches/nccl-$version-legacy-launch.patch"
    dest=${dest:-"$script_dir/../nccl/nccl-$version-legacy-launch"}
else
    dest=${dest:-"$script_dir/../nccl/nccl-$version"}
fi
[[ -f $patch ]] || die "missing $patch"
if [[ $mode == patch-only ]]; then
    if $host_test; then die "--host-test requires a build"; fi
else
    [[ -x $cuda_home/bin/nvcc && -x $cuda_home/bin/cuobjdump ]] || die "set --cuda-home to a CUDA toolkit"
    cuda_home=$(cd "$cuda_home" && pwd -P)
fi

if [[ ! -e $dest && $mode != check-only ]]; then
    mkdir -p "$(dirname "$dest")"
    git clone --depth 1 --branch "$tag" https://github.com/NVIDIA/nccl.git "$dest"
fi
[[ -e $dest/.git ]] || die "expected an NCCL checkout at $dest"
dest=$(cd "$dest" && pwd -P)
[[ $(git -C "$dest" rev-parse --verify HEAD) == "$pin" ]] || die "expected $tag ($pin) at $dest"
if git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
    echo "=== Patch already applied"
else
    [[ $mode != check-only ]] || die "missing $version patch in $dest"
    status=$(git -C "$dest" status --porcelain)
    [[ -z $status ]] || die "use a clean independent --dest for $version"
    git -C "$dest" apply --check "$patch"
    git -C "$dest" apply "$patch"
fi
echo "=== NCCL $version at $pin ($dest) legacy_launch=$legacy_launch"
if [[ $mode == patch-only ]]; then exit 0; fi

build_dir="$dest/$build"
lib="$build_dir/lib/libnccl.so.2"
if [[ $mode == build ]]; then
    plan_flags="-gencode=arch=compute_${plan_arch#sm_},code=$plan_arch"
    if [[ $arch == sm_100 ]]; then plan_flags+=" -DNCCL_PERSISTENT_FP8"; fi
    if ! $legacy_launch; then plan_flags+=" -DNCCL_MULTIMEM_BF16_PLAN"; fi
    log="$dest/$build-persistent-fake-comm.log"
    if ! make -C "$dest" -j"$jobs" src.build CUDA_HOME="$cuda_home" BUILDDIR="$build_dir" \
        NVCC_GENCODE="-gencode=arch=compute_${arch#sm_},code=$arch" \
        PERSISTENT_GENCODE="$plan_flags" >"$log" 2>&1; then
        tail -n 40 "$log" >&2
        die "NCCL build failed, see $log"
    fi
fi
[[ -f $lib ]] || die "missing $lib"
LC_ALL=C grep -aqF "NCCL version $version+cuda" "$lib" || die "expected $version in $lib"
LC_ALL=C grep -aqF 'NCCL_MULTIMEM_FAKE_RANK' "$lib" || die "missing fake rank selection in $lib"
if LC_ALL=C grep -aqF NCCL_MULTIMEM_PDL "$lib"; then
    if $legacy_launch; then die "expected pre-alignment library in $lib"; fi
elif ! $legacy_launch; then
    die "missing aligned persistent launch in $lib. Rebuild in a fresh --dest"
fi
exports=$(nm -D --defined-only "$lib")
for symbol in ncclMultimem{Check,PlanEntrySize,PlanRecord,PlanRecordFirst}; do
    grep -qw "$symbol" <<< "$exports" || die "missing $symbol in $lib"
done
resources=$("$cuda_home/bin/cuobjdump" --dump-resource-usage --gpu-architecture "$plan_arch" "$lib")
for kernel in ncclSymkDevKernel_Persistent_Multimem_Plan{,_Real}; do
    grep -q "Function $kernel:" <<< "$resources" || die "missing $plan_arch $kernel in $lib"
done
if ! $legacy_launch; then
    for role in Fake Real; do
        kernel="ncclSymkDevKernel_Persistent_Multimem_Plan_${role}_BF16"
        [[ $(grep -c "Function .*$kernel" <<< "$resources") -eq 3 ]] ||
            die "expected $plan_arch $role BF16 AG, RS SUM and RS AVG in $lib. Rebuild in a fresh --dest"
    done
fi
echo "=== $plan_arch library: $lib"
if $host_test; then
    if ! $legacy_launch; then
        "$cuda_home/bin/nvcc" -std=c++17 -I"$dest/src/include" "$script_dir/check-persistent-launch.cc" \
            -o "$build_dir/check-persistent-launch"
        "$build_dir/check-persistent-launch"
    fi
    example="$dest/docs/examples/06_device_api/07_persistent_multimem_ag_rs/c/main.cu"
    binary="$build_dir/persistent-fake-comm-host-test"
    "$cuda_home/bin/nvcc" -std=c++17 -arch="$plan_arch" -I"$build_dir/include" "$example" \
        -L"$build_dir/lib" -Xlinker -rpath -Xlinker "$build_dir/lib" -lnccl -o "$binary"
    LD_PRELOAD="$lib" "$binary"
fi
