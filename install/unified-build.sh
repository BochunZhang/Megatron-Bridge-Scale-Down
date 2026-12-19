# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sourced by install.sh. Cache sources and wheels separately from each target venv.
fail() { echo "ERROR: $*" >&2; exit 2; }

remove_build_paths() {
    local var dir kept
    local -a paths
    for var in CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH; do
        [[ -n ${!var:-} ]] || continue
        kept=
        IFS=: read -ra paths <<< "${!var}"
        for dir in "${paths[@]}"; do
            case $dir in
                "$1/include"|"$1/lib"|"$2/include"|"$2/lib"|"$1/include/nccl_device/gin/gdaki") continue ;;
            esac
            kept="${kept:+$kept:}$dir"
        done
        if [[ -n $kept ]]; then export "$var=$kept"; else unset "$var"; fi
    done
}

pip_target() {
    UV_NO_CONFIG=1 uv pip install --python "$PY" --default-index "$UV_DEFAULT_INDEX" "$@"
}

checkout() {
    local dir=$1 url=$2 ref=$3 fetch=$3
    if [[ $ref == refs/tags/* ]]; then fetch="$ref:$ref"; fi
    if [[ ! -d $dir/.git ]]; then
        git init -q "$dir"
    fi
    if ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$dir" fetch --depth 1 "$url" "$fetch"
        git -C "$dir" checkout --detach FETCH_HEAD
    fi
    [[ $(git -C "$dir" rev-parse HEAD) == "$(git -C "$dir" rev-parse "$ref^{commit}")" ]] ||
        fail "Unexpected revision in $dir"
}

# Build into a temporary directory. Only publish completed wheels for reuse.
build_wheel() {
    local name=$1 src=$2 out="$WORK/wheels/$1" tmp
    shift 2
    if ! compgen -G "$out/*.whl" >/dev/null; then
        mkdir -p "$out"
        tmp=$(mktemp -d "$out/build.XXXXXX")
        UV_NO_CONFIG=1 uv build --wheel --python "$PY" --out-dir "$tmp" "$@" "$src"
        mv "$tmp"/*.whl "$out/"
    fi
}

wheel() {
    build_wheel "$@"
    pip_target --no-deps "$WORK/wheels/$1"/*.whl
}

build_torch() {
    local script=install/install-torch-2.13.0-nccl-2.32.3-new.sh
    local dir=$WORK/torch
    local args=(--arch "$SM" --python "$PY" --work-dir "$dir" --jobs "$MAX_JOBS" --nccl-home "$NCCL_HOME")
    if [[ $(uname -m):$SM != aarch64:sm_100 ]]; then dir=$dir/$SM-$(uname -m); fi
    local wheels="$dir/wheels/torch-2.13.0-nccl-2.32.3"
    if [[ -s $SITE/torch/lib/libtorch_cuda.so && -d $SITE/torchvision ]]; then
        bash "$script" "${args[@]}" --check-only && return
        fail 'Existing Torch stack failed validation. Inspect the diagnostics before rebuilding.'
    fi
    if compgen -G "$wheels/torch-*.whl" >/dev/null; then
        if [[ ! -s $SITE/torch/lib/libtorch_cuda.so ]]; then pip_target "$wheels"/torch-*.whl; fi
        if compgen -G "$wheels/torchvision-*.whl" >/dev/null; then
            pip_target "$wheels"/torchvision-*.whl
            bash "$script" "${args[@]}" --check-only
            return
        fi
        args+=(--skip-torch-build)
    fi
    bash "$script" "${args[@]}"
}

build_te() {
    local src=$WORK/te cudnn=$SITE/nvidia/cudnn so file
    export NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=${SM#sm_} NVTE_WITH_NCCL_EP=1
    export NVTE_NO_LOCAL_VERSION=1 NVTE_RELEASE_BUILD=0
    export CUDNN_PATH=$TARGET/cudnn CUDNN_HOME=$cudnn
    mkdir -p "$CUDNN_PATH/lib"
    ln -sfn "$cudnn/include" "$CUDNN_PATH/include"
    for so in "$cudnn"/lib/lib*.so.*; do
        [[ -r $so ]] || fail "Missing cuDNN library under $cudnn"
        file=${so##*/}
        ln -sfn "$so" "$CUDNN_PATH/lib/${file%%.so.*}.so"
    done
    export CUDNN_INCLUDE_PATH=$cudnn/include CUDNN_LIBRARY_PATH=$CUDNN_PATH/lib
    export CPATH="$cudnn/include:$CPATH" LIBRARY_PATH="$CUDNN_LIBRARY_PATH:$LIBRARY_PATH"
    export LD_LIBRARY_PATH="$cudnn/lib:$LD_LIBRARY_PATH"
    export NVTE_CMAKE_EXTRA_ARGS="-DCUDNN_INCLUDE_DIR=$cudnn/include -DNCCL_INCLUDE_DIR=$NCCL_HOME/include"
    if [[ $SM == sm_100 ]]; then
        pip_target 'nvidia-cutlass-dsl[cu13]==4.8.0' apache-tvm-ffi
        export NVTE_WITH_CUTEDSL=1
    else
        export NVTE_WITH_CUTEDSL=0
    fi
    pip_target 'nvidia-cudnn-frontend==1.29.0' einops importlib-metadata onnx onnxscript pydantic nvdlfw-inspect
    if [[ ! -s $ep_dir/lib/libnccl_ep.so ]] || ! compgen -G "$WORK/wheels/te/*.whl" >/dev/null; then
        checkout "$src" https://github.com/NVIDIA/TransformerEngine.git 7457e47d26d9d02dfb783007335dfbe75e1b90a8
        git -C "$src" submodule update --init --recursive --depth 1
        if [[ ! -s $ep_dir/lib/libnccl_ep.so && -d $WORK/wheels/te ]]; then
            mv "$WORK/wheels/te" "$WORK/wheels/te.incomplete.$(date +%s)"
        fi
    fi
    wheel te "$src" --no-build-isolation
    [[ -s $ep_dir/lib/libnccl_ep.so ]] || fail "Missing TE NCCL-EP library at $ep_dir"
}

build_apex() (
    local src=$WORK/apex
    checkout "$src" https://github.com/NVIDIA/apex.git refs/tags/25.09
    # Apex 25.09 hardcodes architectures removed by CUDA 13.
    sed -i '440,446s/version_dependent_macros + cc_flag,/version_dependent_macros,/' "$src/setup.py"
    export APEX_CPP_EXT=1 APEX_CUDA_EXT=1 APEX_ALL_CONTRIB_EXT=0 APEX_PARALLEL_BUILD=1
    wheel apex "$src" --no-build-isolation
)

build_stack() {
    pip_target 'setuptools<80' 'cmake>=3.21' wheel pip build ninja 'pybind11[global]' packaging numpy cython pyyaml
    local flags=(--arch "$SM" --jobs "$MAX_JOBS")
    if [[ -s $nccl_dir/lib/libnccl.so && -s $nccl_dir/include/nccl.h ]]; then
        flags+=(--check-only)
    fi
    bash install/install-nccl-2.32.3.sh "${flags[@]}"
    export NCCL_HOME="$nccl_dir"
    export CPLUS_INCLUDE_PATH="$NCCL_HOME/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CFLAGS="-I$CUDA_HOME/include/cccl -DNDEBUG" CXXFLAGS="-I$CUDA_HOME/include/cccl -DNDEBUG"
    build_torch
    export CPATH="$CUDA_HOME/include/cccl:$CUDA_HOME/include:$NCCL_HOME/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$NCCL_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export CUDA_PATH=$CUDA_HOME FORCE_CUDA=1
    build_te
    export NCCL_EP_HOME="$ep_dir"
    export LD_LIBRARY_PATH="$NCCL_EP_HOME/lib:$LD_LIBRARY_PATH"
    build_apex
}

nvrx_ready() {
    "$PY" - <<'PY'
from importlib.metadata import PackageNotFoundError, version

try:
    if version("nvidia-resiliency-ext") != "0.6.0":
        raise SystemExit(1)
except PackageNotFoundError:
    raise SystemExit(1)
import torch
import nvrx_cupti_module
PY
}

locked_nvrx_wheel() {
    "$PY" - "$ROOT/uv.lock" <<'PY'
import sys
import tomllib
from pathlib import Path
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

packages = tomllib.loads(Path(sys.argv[1]).read_text())["package"]
package = next(p for p in packages if p["name"] == "nvidia-resiliency-ext" and p["version"] == "0.6.0")
supported = set(sys_tags())
for wheel in package["wheels"]:
    if supported.intersection(parse_wheel_filename(wheel["url"].split("/")[-1])[3]):
        sys.stdout.write(wheel["url"] + "#" + wheel["hash"].replace(":", "=", 1))
        break
PY
}

install_nvrx() {
    local src=$WORK/nvrx cache=$WORK/wheels/nvrx url
    local options=(--no-deps --only-binary :all:)
    if nvrx_ready; then
        echo 'Reusing NVRx 0.6.0 with CUPTI'
        return
    fi
    # Replace a broken same-version installation, but allow normal uv cache hits
    # when the package is absent.
    if "$PY" -c 'from importlib.metadata import version; version("nvidia-resiliency-ext")' 2>/dev/null; then
        options+=(--reinstall-package nvidia-resiliency-ext)
    fi
    if compgen -G "$cache/*.whl" >/dev/null; then
        if pip_target "${options[@]}" "$cache"/*.whl && nvrx_ready; then return; fi
        mv "$cache" "$cache.incompatible.$(date +%s)"
    fi
    echo 'Checking Aliyun for a compatible NVRx 0.6.0 wheel'
    if pip_target "${options[@]}" nvidia-resiliency-ext==0.6.0 && nvrx_ready; then return; fi
    url=$(locked_nvrx_wheel)
    if [[ -n $url ]]; then
        echo 'Trying the compatible NVIDIA wheel pinned in uv.lock'
        if pip_target "${options[@]}" "$url" && nvrx_ready; then return; fi
    fi
    echo 'No usable NVRx wheel. Building 0.6.0 with CUPTI from source.'
    checkout "$src" https://github.com/NVIDIA/nvidia-resiliency-ext.git 6c5f2a13c7688d92a7ac7ee6e464721eb8b7345d
    build_wheel nvrx "$src"
    pip_target --no-deps --reinstall-package nvidia-resiliency-ext "$cache"/*.whl
    nvrx_ready || fail 'NVRx 0.6.0 or its CUPTI extension failed verification'
}

install_framework() {
    local stamp=$TARGET/.bridge-sync key
    install_nvrx
    key=$(sha256sum uv.lock pyproject.toml "$MCORE/pyproject.toml" install/unified-build.sh)
    if [[ -f $stamp && $(cat "$stamp") == "$key" ]] &&
        "$PY" -c 'from importlib.metadata import version; version("megatron-core"); version("megatron-bridge")'; then
        echo 'Reusing synchronized Bridge environment'
        return
    fi
    local sync=(--frozen --inexact --no-install-package nvidia-cudnn-frontend)
    uv sync "${sync[@]}" --only-group build
    uv sync "${sync[@]}" --group build --extra te --no-install-project \
        --no-install-package transformer-engine --no-install-package nvidia-resiliency-ext
    # Core is an editable path dependency in uv.lock. Build Bridge against our local Torch.
    pip_target 'setuptools<80'
    pip_target --no-deps --no-build-isolation -e "$ROOT"
    printf '%s\n' "$key" > "$stamp"
}

install_extensions() {
    local rev src=$WORK/$EP
    if [[ -n $DS ]]; then
        checkout "$WORK/deepspeed" https://github.com/deepspeedai/DeepSpeed.git 5e97e02c66bdc279d03c4ea6faf1d97960b16dd8
        if [[ ! -f $TARGET/.deepspeed-ready ]] || ! "$PY" -c 'from importlib.metadata import version; version("deepspeed")'; then
            pip_target --no-build-isolation "$WORK/deepspeed"
            touch "$TARGET/.deepspeed-ready"
        fi
    fi
    case $EP in
        '') return 0 ;;
        hybrid-ep) rev=34152ae28f80bcc3ee38d7a12cb2ad87cfd4ea72 ;;
        deep-ep-v1) rev=9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee ;;
        deep-ep-v2) rev=018f21ea62c6c2888d9b46806aad6d90b399b23d ;;
    esac
    checkout "$src" https://github.com/deepseek-ai/DeepEP.git "$rev"
    export EP_NCCL_ROOT_DIR=$NCCL_HOME
    local nv=$SITE/nvidia/nvshmem
    [[ -r $nv/lib/libnvshmem_host.so.3 ]] || fail "Missing Torch NVSHMEM in $nv"
    if [[ ! -e $nv/lib/libnvshmem_host.so ]]; then ln -s libnvshmem_host.so.3 "$nv/lib/libnvshmem_host.so"; fi
    unset NVSHMEM_DIR
    pip_target pynvml
    if [[ $EP == hybrid-ep ]]; then
        git -C "$src" submodule update --init --recursive --depth 1
        # Limit the nested NCCL build and expose CUDA 13's CCCL headers to the JIT.
        sed -i 's/"make", "-j", "src.build"/"make", "-j" + os.environ["MAX_JOBS"], "src.build"/' "$src/setup.py"
        sed -i 's|+ get_env("CUDA_HOME") + "/include ";|+ get_env("CUDA_HOME") + "/include -I" + get_env("CUDA_HOME") + "/include/cccl ";|' "$src/csrc/hybrid_ep/jit/compiler.cu"
        export HYBRID_EP_MULTINODE=1 RDMA_CORE_HOME=$WORK/rdma-core
        mkdir -p "$RDMA_CORE_HOME"
        ln -sfn /usr/include "$RDMA_CORE_HOME/include"
        ln -sfn "/usr/lib/$(gcc -print-multiarch)" "$RDMA_CORE_HOME/lib"
    fi
    if [[ $EP == deep-ep-v2 ]]; then
        # Every file in this venv has "nccl" in its path. Match the library basename.
        sed -i "s/if 'nccl' in line]/if os.path.basename(line.strip()).startswith('libnccl.so')]/" "$src/deep_ep/__init__.py"
    fi
    # EP wheels embed absolute NVSHMEM paths in their RPATH.
    wheel "$NAME" "$src" --no-build-isolation
}

verify_stack() {
    "$PY" - "$ROOT" "$DS" "$EP" <<'PY'
import ctypes
import logging
import os
import sys
from importlib.metadata import version
from pathlib import Path

import torch
import torchvision
import transformer_engine.pytorch
import apex
import fused_weight_gradient_mlp_cuda
import transformers
import megatron.core
import megatron.bridge
import nvidia_resiliency_ext
import nvrx_cupti_module

root = Path(sys.argv[1])
assert Path(megatron.core.__file__).resolve().is_relative_to(root / "3rdparty/Megatron-LM")
assert Path(megatron.bridge.__file__).resolve().is_relative_to(root / "src")
assert version("transformer-engine") == "2.21.0"
assert version("nvidia-resiliency-ext") == "0.6.0"
assert torch.cuda.nccl.version()[:3] == (2, 32, 3)
ctypes.CDLL(os.environ["NCCL_EP_HOME"] + "/lib/libnccl_ep.so")
if sys.argv[2]:
    import deepspeed
if sys.argv[3]:
    import deep_ep
    if sys.argv[3] == "hybrid-ep":
        import hybrid_ep_cpp
logging.basicConfig(level=logging.INFO)
logging.info("Torch %s, torchvision %s, Transformers %s", torch.__version__, torchvision.__version__, transformers.__version__)
PY
}
