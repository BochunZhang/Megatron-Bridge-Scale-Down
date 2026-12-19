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

# NCCL 2.32.3 source + build for examples/gb200/nvls-collective-cpp.
#
#   1. Clone tag v2.32.3-1 into <megatron-bridge>/nccl/nccl-2.32.3. An existing checkout is reused
#      only if it is that version.
#   2. Build libnccl.so for sm_100 (GB200) into <nccl-2.32.3>/build or for sm_90 (Hopper)
#      into <nccl-2.32.3>/build-sm_90.
#   3. Check the target SASS and the compiled features:
#      AllGather_TmaSTMC (TMA + multimem), AllGather_STMC, ReduceScatter_LDMC (multimem.ld_reduce),
#      the copy-engine AllGather and the per-call ncclCollConfig_t API. For sm_100, also check
#      the GB200 benchmark's runtime prerequisites.
#
# The torch side (which NCCL torch was built with / loads) is probe-torch-nccl-version.sh.
#
# Usage:
#   ./install/install-nccl-2.32.3.sh [--arch sm_100|sm_90] [--dest DIR] [--cuda-home DIR] [--jobs N] [--check-only]
#
#   --arch ARCH      GPU target, sm_100 (default) or sm_90
#   --dest DIR      Source tree (default: <megatron-bridge>/nccl/nccl-2.32.3)
#   --cuda-home DIR CUDA toolkit, >= 12.8 for sm_100 or >= 12.1 for sm_90 (default: CUDA_HOME or /usr/local/cuda)
#   --jobs N        make -j (default: nproc)
#   --check-only    Skip clone and build; only run the checks on an existing build

set -euo pipefail

NCCL_TAG="v2.32.3-1"
NCCL_REPO="https://github.com/NVIDIA/nccl.git"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
arch=sm_100
dest="${repo_root}/nccl/nccl-2.32.3"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
# GNU nproc returns OMP_NUM_THREADS when it is set, and training environments usually export
# OMP_NUM_THREADS=1; drop it (and OMP_THREAD_LIMIT) so only the CPU affinity mask counts.
jobs="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 16)"
check_only=false

die() {
    echo "ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            [[ $# -ge 2 ]] || die "--arch requires sm_100 or sm_90"
            arch="$2"
            shift 2 ;;
        --dest) dest="$2"; shift 2 ;;
        --cuda-home) cuda_home="$2"; shift 2 ;;
        --jobs) jobs="$2"; shift 2 ;;
        --check-only) check_only=true; shift ;;
        -h|--help) sed -n '/^# Usage:/,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

case "$arch" in
    sm_100) build_name=build; min_cuda_minor=8 ;;
    sm_90) build_name=build-sm_90; min_cuda_minor=1 ;;
    *) die "invalid --arch '${arch}' (expected sm_100 or sm_90)" ;;
esac
gencode="-gencode=arch=compute_${arch#sm_},code=${arch}"
failures=0
ok() { echo "  [ok]   $*"; }
bad() { echo "  [FAIL] $*"; failures=$(( failures + 1 )); }
note() { echo "  [warn] $*"; }

[[ -x "${cuda_home}/bin/nvcc" ]] || die "nvcc not found under ${cuda_home}; pass --cuda-home"
cuda_version="$("${cuda_home}/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
echo "CUDA toolkit: ${cuda_home} (${cuda_version})"
cuda_major="${cuda_version%%.*}"
cuda_minor="${cuda_version#*.}"
if (( cuda_major < 12 || (cuda_major == 12 && cuda_minor < min_cuda_minor) )); then
    die "CUDA ${cuda_version:-unknown} is too old for ${arch} with NVLS enabled (need CUDA 12.${min_cuda_minor} or newer)"
fi

################################################################################
# 1. Source

if ! $check_only; then
    if [[ -d "${dest}/.git" ]]; then
        echo "=== Reusing ${dest}"
    elif [[ -e "$dest" ]]; then
        die "${dest} exists but is not a git checkout; move it away or pass --dest"
    else
        echo "=== Cloning NCCL ${NCCL_TAG} into ${dest}"
        mkdir -p "$(dirname -- "$dest")"
        git clone --depth 1 --branch "$NCCL_TAG" "$NCCL_REPO" "$dest"
    fi
fi
[[ -f "${dest}/makefiles/version.mk" ]] || die "${dest} is not an NCCL source tree"
dest="$(cd -- "$dest" && pwd -P)"
build_dir="${dest}/${build_name}"
build_log="${dest}/${build_name}.log"
lib="${build_dir}/lib/libnccl.so"
version="$(awk -F':= *' '/^NCCL_MAJOR/{a=$2} /^NCCL_MINOR/{b=$2} /^NCCL_PATCH/{c=$2} END{print a"."b"."c}' "${dest}/makefiles/version.mk")"
[[ "$version" == "2.32.3" ]] || die "${dest} is NCCL ${version}, expected 2.32.3; pass another --dest"
if git -C "$dest" rev-parse --git-dir >/dev/null 2>&1; then
    echo "source: $(git -C "$dest" describe --tags --always 2>/dev/null) $(git -C "$dest" status --porcelain | wc -l | tr -d ' ') modified file(s)"
fi

################################################################################
# 2. Export the device headers before compiling any library or device objects.
# gin_gdaki.h includes doca_gpunetio/... relative to the exported gdaki directory.
doca_path=src/transport/net_ib/gdaki/doca-gpunetio
doca_src="$dest/$doca_path"
gdaki="$build_dir/include/nccl_device/gin/gdaki"
doca_header="$gdaki/doca_gpunetio/doca_gpunetio_device.h"
if ! $check_only && [[ ! -e $doca_src/include/doca_gpunetio_device.h && -e $dest/.git ]]; then
    # Recover missing tracked headers from the local index without overwriting edits.
    git -C "$dest" ls-files --deleted -z -- "$doca_path/include" |
        git -C "$dest" checkout-index -z --stdin
fi
[[ -s "$doca_src/include/doca_gpunetio_device.h" ]] ||
    die "Incomplete NCCL checkout: missing $doca_src/include/doca_gpunetio_device.h (bundled in $NCCL_TAG)"

if ! $check_only; then
    # Older GNU Make can choose a more general copy rule that only creates
    # the parent include directory. Keep source and exported trees separate.
    mkdir -p "$gdaki"/doca_gpunetio/{common,device} \
        "$build_dir/include/nccl_device"/{impl,gin/{efa_gda,gpi,proxy},transport/net_efa_gda/efa-dp-direct/include/{common,device}}
    make_args=(-C "$dest" CUDA_HOME="$cuda_home" BUILDDIR="$build_dir"
               DOCA_HOME="$doca_src" NVCC_GENCODE="$gencode")
    if ! make "${make_args[@]}" src.headers >"$build_log" 2>&1; then
        tail -n 40 "$build_log" >&2
        die "NCCL header export failed (full log in $build_log)"
    fi
fi
[[ -s "$doca_header" ]] || die "Missing $doca_header; rerun without --check-only"

if ! $check_only; then
    echo "=== Building libnccl.so for ${arch} (make -j${jobs})"
    if ! CPATH="$gdaki${CPATH:+:$CPATH}" make "${make_args[@]}" -j"$jobs" src.build >>"$build_log" 2>&1; then
        tail -n 40 "$build_log" >&2
        die "build failed (full log in ${build_log})"
    fi
    grep -m1 "NVCC_GENCODE is" "$build_log" || true
fi
[[ -f "$lib" ]] || die "${lib} not found; build first (drop --check-only)"

################################################################################
# 3. Checks

echo "=== Source: the kernels and switches the benchmark relies on"
src="${dest}/src"
for kernel in AllGather_TmaSTMC AllGather_STMC ReduceScatter_LDMC; do
    grep -q "\"${kernel}\"" "${src}/include/sym_kernels.h" && ok "symmetric kernel ${kernel} is in ncclSymKernelStr" \
        || bad "symmetric kernel ${kernel} missing from src/include/sym_kernels.h"
done
grep -q 'NCCL_PARAM(SymTmaEnable, "SYM_TMA_ENABLE", 1)' "${src}/sym_kernels.cc" \
    && ok "NCCL_SYM_TMA_ENABLE defaults to 1 (sym_kernels.cc)" || bad "NCCL_SYM_TMA_ENABLE default changed"
grep -q 'NCCL_PARAM(WinEnable, "WIN_ENABLE", 1)' "${src}/init.cc" \
    && ok "NCCL_WIN_ENABLE defaults to 1 (init.cc)" || bad "NCCL_WIN_ENABLE default changed"
grep -q 'ncclResult_t ncclCeAllGather(' "${src}/ce_coll.cc" && grep -q 'CE_COLL_AG_MULTICAST_THRESHOLD' "${src}/ce_coll.cc" \
    && ok "copy-engine AllGather with the multicast/unicast switch (ce_coll.cc)" || bad "CE AllGather not found in ce_coll.cc"
grep -q '"SYMK_TmaSTMC"' "${src}/config/algorithm_registry.cc" \
    && ok "algSelection knows SYMK_TmaSTMC / SYMK_STMC / SYMK_LDMC" || bad "algorithm_registry.cc has no SYMK_TmaSTMC"

echo "=== Library: ${lib}"
# Capture the tool output before grepping: in `tool | grep -q` grep exits on the first match, the tool
# dies of SIGPIPE (141) on its next write, and pipefail turns that into a failed check.
exports="$(nm -D --defined-only "$lib" 2>/dev/null || true)"
for symbol in ncclAllGatherConfig ncclReduceScatterConfig ncclCommWindowRegister ncclMemAlloc ncclCommQueryProperties; do
    grep -qw "$symbol" <<<"$exports" && ok "exports ${symbol}" || bad "does not export ${symbol}"
done
# NVLS / multicast is compiled in only under CUDART_VERSION >= 12010 (src/transport/nvls.cc);
# otherwise ncclNvlsInit is a stub and NCCL_NVLS_ENABLE=1 can never take effect. The INFO string
# below exists only in the real branch, so finding it in the library proves NVLS was built.
grep -aq "NVLS multicast support is" "$lib" && ok "NVLS / multicast transport compiled in (CUDART >= 12.1)" \
    || bad "NVLS transport is the stub in ${lib}; rebuild with a CUDA >= 12.1 toolkit"
cuobjdump="${cuda_home}/bin/cuobjdump"
if [[ -x "$cuobjdump" ]]; then
    # The TMA/multimem kernel bodies are compiled under __CUDA_ARCH__ >= 900
    # (src/device/symmetric/generate.py). Check the selected target separately from the kernel symbols.
    elfs="$("$cuobjdump" --list-elf "$lib" 2>/dev/null || true)"
    grep -qwF "$arch" <<<"$elfs" && ok "fatbin holds ${arch} SASS" \
        || bad "no ${arch} SASS in ${lib} (rebuild with --arch ${arch})"
    symbols="$("$cuobjdump" --dump-elf-symbols "$lib" 2>/dev/null || true)"
    for kernel in AllGather_TmaSTMC AllGather_STMC ReduceScatter_LDMC_sum_bf16 ReduceScatter_LDMC_sum_f32; do
        grep -q "ncclSymkDevKernel_${kernel}" <<<"$symbols" && ok "device kernel ncclSymkDevKernel_${kernel}" \
            || bad "device kernel ncclSymkDevKernel_${kernel} not in the fatbin"
    done
else
    note "${cuobjdump} not found; skipped the SASS checks"
fi

if [[ "$arch" == sm_100 ]]; then
    echo "=== Runtime switches that would turn the measured paths off"
    # NCCL also reads NCCL_CONF_FILE, ~/.nccl.conf and /etc/nccl.conf (src/misc/param.cc).
    conf_files=("${NCCL_CONF_FILE:-}" "${HOME}/.nccl.conf" /etc/nccl.conf)
    check_switch() {
        local name="$1" off="$2" why="$3" file
        if [[ "${!name:-}" == "$off" ]]; then
            bad "${name}=${off} in the environment: ${why}"
        fi
        for file in "${conf_files[@]}"; do
            [[ -n "$file" && -f "$file" ]] || continue
            if grep -Eq "^[[:space:]]*${name}[[:space:]]*=[[:space:]]*${off}[[:space:]]*$" "$file"; then
                bad "${name}=${off} in ${file}: ${why}"
            fi
        done
    }
    check_switch NCCL_SYM_TMA_ENABLE 0 "removes AllGather_TmaSTMC / ReduceScatter_TmaLD"
    check_switch NCCL_WIN_ENABLE 0 "no symmetric windows, so no symmetric kernels and no CE collectives"
    check_switch NCCL_CUMEM_ENABLE 0 "symmetricSupport requires cuMem (init.cc)"
    # NCCL_NVLS_ENABLE is runtime-only (default 2 = on when the GPU reports multicast support,
    # src/transport/nvls.cc). run_nvls_collective_benchmark.sh exports it per pass (ring 0, all others 1),
    # and an exported value beats nccl.conf (setenv(..., 0) in src/os/linux.cc), so a 0 here only
    # matters for runs outside the launcher.
    for file in ENV "${conf_files[@]}"; do
        if [[ "$file" == ENV ]]; then
            value="${NCCL_NVLS_ENABLE:-}" where="the environment"
        else
            [[ -n "$file" && -f "$file" ]] || continue
            value="$(sed -n 's/^[[:space:]]*NCCL_NVLS_ENABLE[[:space:]]*=[[:space:]]*\([0-9]*\).*/\1/p' "$file" | tail -1)"
            where="$file"
        fi
        [[ "$value" == 0 ]] && note "NCCL_NVLS_ENABLE=0 in ${where}; the launcher overrides it, set NCCL_NVLS_ENABLE=1 for manual runs"
    done
    for name in NCCL_ALGO NCCL_SYM_KERNEL NCCL_CTA_POLICY; do
        [[ -n "${!name:-}" ]] && note "${name}=${!name} is set here; run_nvls_collective_benchmark.sh unsets it per pass"
    done

    if command -v nvidia-smi >/dev/null; then
        echo "=== GPU / driver"
        driver_cuda="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)"
        caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | tr '\n' ' ')"
        echo "  driver CUDA version ${driver_cuda:-?}, compute capability ${caps:-?}"
        # ncclSymkTmaAvailable: minCompCap >= 100; ncclCeImplemented: driver >= 12.5.
        for cap in $caps; do
            [[ "${cap%%.*}" -ge 10 ]] && ok "compute capability ${cap} >= 10.0 (TMA kernels)" || bad "compute capability ${cap} < 10.0: no TMA kernels"
        done
        if [[ -n "$driver_cuda" ]]; then
            dmaj="${driver_cuda%%.*}" dmin="${driver_cuda#*.}"
            (( dmaj > 12 || (dmaj == 12 && ${dmin%%.*} >= 5) )) && ok "driver CUDA ${driver_cuda} >= 12.5 (CE collectives)" \
                || bad "driver CUDA ${driver_cuda} < 12.5: no CE collectives"
        fi
        nvidia-smi -q 2>/dev/null | grep -iE "^ *(Fabric|State|Status|Clique ID|Cluster UUID)" | sort | uniq -c | sed 's/^/  /' || true
    else
        note "nvidia-smi not found; GPU / driver checks skipped (run this on the GB200 node)"
    fi
    echo
    echo "Multicast support, the LSA team size and TMA shared-memory limits are only known once a"
    echo "communicator exists; nvls_collective_bench checks them per group and stops with the reason."
fi

echo
if (( failures )); then
    die "${failures} check(s) failed"
fi
echo "=== NCCL 2.32.3 ready: NCCL_HOME=${build_dir}"
echo "  library: ${build_dir}/lib/libnccl.so (-> libnccl.so.2), headers: ${build_dir}/include"
if [[ "$arch" == sm_100 ]]; then
    echo "  make -C examples/gb200/nvls-collective-cpp NCCL_HOME=${build_dir} CUDA_HOME=${cuda_home}"
fi
