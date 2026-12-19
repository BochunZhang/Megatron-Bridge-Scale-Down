#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT=$(pwd -P)
cd "$ROOT"
source install/unified-build.sh

usage() {
    cat <<'HELP'
bash install.sh [--arch blackwell|hopper] [--deepspeed] [--ep hybrid-ep|deep-ep-v1|deep-ep-v2]
Default: detect compute capability with nvidia-smi, build NCCL-EP, no optional extensions.
Requires Linux, Git, CUDA 13.0/13.2, root for missing apt packages. JOBS controls build parallelism.
Repeat the same command to resume. GitHub downloads skip certificate verification.
HELP
}

configure() {
    local arch= capability
    EP= DS=
    while (( $# )); do
        case $1 in
            --help|-h) usage; exit 0 ;;
            --arch) [[ -z $arch && -n ${2:-} ]] || fail 'Specify --arch once'
                    arch=$2; shift ;;
            --deepspeed) DS=deepspeed ;;
            --ep) [[ -z $EP ]] || fail 'Choose only one EP implementation'
                  case ${2:-} in
                      hybrid-ep|deep-ep-v1|deep-ep-v2) EP=$2; shift ;;
                      *) fail 'Expected --ep hybrid-ep|deep-ep-v1|deep-ep-v2' ;;
                  esac ;;
            *) usage >&2; fail "Unknown option: $1" ;;
        esac
        shift
    done
    if [[ -z $arch ]]; then
        capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u) || capability=
        case $capability in
            10.0) arch=blackwell ;;
            9.0) arch=hopper ;;
            *) fail 'Cannot identify a single GPU target. Pass --arch blackwell or --arch hopper' ;;
        esac
    fi
    unset FLASH_MLA_DISABLE_SM90 FLASH_MLA_DISABLE_SM100
    case $arch in
        blackwell) SM=sm_100; build=build; export TORCH_CUDA_ARCH_LIST=10.0 FLASH_MLA_DISABLE_SM90=1 ;;
        hopper) SM=sm_90; build=build-sm_90; export TORCH_CUDA_ARCH_LIST=9.0 FLASH_MLA_DISABLE_SM100=1 ;;
        *) fail 'Expected --arch blackwell|hopper' ;;
    esac
    NAME=python3.12-torch2.13-nccl2.32.3-engine2.21${DS:+-$DS}${EP:+-$EP}
    TARGET=$ROOT/.venv/$NAME
    PY=$TARGET/bin/python
    MCORE=$ROOT/3rdparty/Megatron-LM
    WORK=$ROOT/.install/$SM-$(uname -m)
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    nccl_dir=$ROOT/nccl/nccl-2.32.3/$build
    ep_dir=$WORK/te/3rdparty/nccl-extensions/build
    # A retry may start in a shell that has already activated this environment.
    remove_build_paths "${NCCL_HOME:-$nccl_dir}" "${NCCL_EP_HOME:-$ep_dir}"
    unset NCCL_HOME NCCL_EP_HOME
    export PATH="$CUDA_HOME/bin:$PATH"
    export NVTE_BUILD_NUM_PHILOX_ROUNDS=3 NVCC_THREADS=16 MAX_JOBS=${JOBS:-8}
    export MAMBA_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE
    export UV_HTTP_TIMEOUT=120 UV_LINK_MODE=copy UV_CACHE_DIR=$ROOT/.uv-cache
    export UV_PYTHON_BIN_DIR=$ROOT/.install/bin UV_TOOL_DIR=$ROOT/.install/uv-tools
    export UV_PYTHON_INSTALL_DIR=$ROOT/.python UV_PROJECT_ENVIRONMENT=$TARGET
    export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/
    unset UV_NO_SYNC UV_NO_CONFIG UV_INDEX UV_EXTRA_INDEX_URL UV_INDEX_URL UV_NO_CACHE PYTHONHOME PYTHONPATH
}

# Process-local settings inherited by git submodules, uv and nested build scripts.
configure_downloads() {
    export PATH="$ROOT/install/git-retry:$PATH"
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy PIP_PROXY
    export PIP_INDEX_URL=$UV_DEFAULT_INDEX PIP_CONFIG_FILE=/dev/null
    unset PIP_EXTRA_INDEX_URL
    git_config http.proxy ''
    git_config http.https://github.com/.proxy ''
    git_config http.https://github.com/.sslVerify false
    export UV_INSECURE_HOST="github.com release-assets.githubusercontent.com objects.githubusercontent.com"
    export UV_HTTP_RETRIES=5
    echo 'Warning: GitHub certificate verification disabled for installer downloads only.' >&2
}

git_config() {
    local i=${GIT_CONFIG_COUNT:-0}
    export "GIT_CONFIG_KEY_$i=$1" "GIT_CONFIG_VALUE_$i=$2" GIT_CONFIG_COUNT=$((i+1))
}

prepare_mcore() {
    local branch
    branch=$(git config -f .gitmodules --get submodule.3rdparty/Megatron-LM.branch)
    if [[ ! -e $MCORE/.git ]]; then
        git submodule update --init -- 3rdparty/Megatron-LM
    fi
    if [[ $(git -C "$MCORE" branch --show-current) != "$branch" ]]; then
        [[ -z $(git -C "$MCORE" status --porcelain) ]] || fail "Uncommitted changes in $MCORE"
        if git -C "$MCORE" show-ref --verify --quiet "refs/heads/$branch"; then
            git -C "$MCORE" switch "$branch"
        else
            git -C "$MCORE" show-ref --verify --quiet "refs/remotes/origin/$branch" ||
                git -C "$MCORE" fetch origin "refs/heads/$branch:refs/remotes/origin/$branch"
            git -C "$MCORE" switch --track "origin/$branch"
        fi
    fi
    git -C "$MCORE" rev-parse HEAD
}

system_tools() {
    local packages=(build-essential cmake ninja-build make git curl wget ca-certificates
        pkg-config patchelf unzip zip gfortran libopenblas-dev libssl-dev libnuma-dev
        libjpeg-dev libpng-dev libwebp-dev libibverbs-dev librdmacm-dev libaio-dev)
    if [[ ! -f $WORK/apt.ready ]] || ! dpkg-query -W -f='${Status}\n' "${packages[@]}" 2>/dev/null |
        awk '$0!="install ok installed"{bad=1} END{exit bad}'; then
        (( EUID == 0 )) || fail 'Missing apt packages. Run as root'
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
        touch "$WORK/apt.ready"
    fi
    if ! command -v uv >/dev/null; then
        curl -fsSL --retry 3 https://astral.sh/uv/install.sh -o "$WORK/uv-install.sh"
        UV_INSTALL_DIR="$ROOT/.install/bin" UV_NO_MODIFY_PATH=1 sh "$WORK/uv-install.sh"
    fi
}

configure_uv_path() {
    # Patch existing environments too, without replacing custom activation lines.
    local file
    for file in "$TARGET/bin/activate" "$TARGET/bin/scale-down.env"; do
        [[ -f $file ]] || continue
        if ! grep -qxF '# Scale-Down uv PATH' "$file"; then
            cat >> "$file" <<'ACTIVATE'

# Scale-Down uv PATH
_scale_down_bin="${VIRTUAL_ENV%/*/*}/.install/bin"
case ":$PATH:" in
    *":$_scale_down_bin:"*) ;;
    *) export PATH="$VIRTUAL_ENV/bin:$_scale_down_bin:${PATH#"$VIRTUAL_ENV/bin:"}" ;;
esac
unset _scale_down_bin
ACTIVATE
        fi
    done
}

environment() {
    local version=3.12.12 base=$ROOT/.python/python-3.12.12
    local managed="$ROOT/.python/cpython-$version-linux-$(uname -m)-gnu/bin/python"
    if [[ ! -x $PY || ! -f $TARGET/bin/activate ]]; then
        [[ -x $managed ]] || uv python install "$version" --install-dir "$ROOT/.python"
        [[ -x $managed ]] || fail "Missing managed interpreter $managed"
        [[ -x $base/bin/python && -f $base/bin/activate ]] || "$managed" -m venv "$base"
        source "$base/bin/activate"
        UV_NO_CONFIG=1 uv pip install --python "$base/bin/python" virtualenv
        deactivate
        source "$base/bin/activate"
        "$base/bin/python" -m virtualenv -p "$base/bin/python" "$TARGET"
        deactivate
    fi
    "$PY" -c 'import sys; assert sys.version_info[:3] == (3,12,12) and sys.base_prefix.startswith(sys.argv[1]+"/")' "$ROOT/.python"
    local activate=$TARGET/bin/activate
    if [[ -f $TARGET/.gpu-target && $(cat "$TARGET/.gpu-target") != "$SM-$(uname -m)" ]]; then
        fail "Environment $TARGET belongs to a different architecture. Use a separate checkout."
    fi
    echo "$SM-$(uname -m)" > "$TARGET/.gpu-target"
    if ! grep -q '^# Scale-Down environment$' "$activate"; then
        {
            echo '# Scale-Down environment'
            echo 'export VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" UV_NO_SYNC=1'
            printf 'export UV_CACHE_DIR=%q UV_PYTHON_INSTALL_DIR=%q UV_DEFAULT_INDEX=%q\n' "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_DEFAULT_INDEX"
            printf 'export NCCL_HOME=%q NCCL_EP_HOME=%q CUDA_HOME=%q\n' "$nccl_dir" "$ep_dir" "$CUDA_HOME"
            echo 'export CPLUS_INCLUDE_PATH="$NCCL_HOME/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"'
            echo 'export LD_LIBRARY_PATH="$NCCL_HOME/lib:$NCCL_EP_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
        } > "$TARGET/bin/scale-down.env"
        cat "$activate" "$TARGET/bin/scale-down.env" > "$activate.new"
        mv "$activate.new" "$activate"
    fi
    configure_uv_path
    # The runtime activation script (including older copies) exports NCCL paths.
    # Select only the Python environment here, before the libraries exist.
    export VIRTUAL_ENV="$TARGET" UV_PROJECT_ENVIRONMENT="$TARGET" PATH="$TARGET/bin:$PATH"
    SITE=$("$PY" -c 'import sysconfig,sys; sys.stdout.write(sysconfig.get_path("purelib"))')
}

main() {
    configure "$@"
    [[ $(uname -s) == Linux && $(uname -m) =~ ^(aarch64|x86_64)$ ]] || fail 'Requires Linux aarch64 or x86_64'
    [[ -x $CUDA_HOME/bin/nvcc ]] || fail 'Set CUDA_HOME to the CUDA toolkit directory'
    [[ $MAX_JOBS =~ ^[1-9][0-9]*$ ]] || fail 'JOBS must be a positive integer'
    export PATH="$ROOT/.install/bin:$PATH"
    mkdir -p "$WORK" "$UV_CACHE_DIR" "$UV_PYTHON_BIN_DIR"
    exec 9>"$ROOT/.install/install.lock"
    flock -n 9 || fail 'Another installer is running in this repository'
    trap 'echo "Installation failed at ${BASH_SOURCE[0]}:$LINENO. Repeat the same command to resume." >&2' ERR
    configure_downloads
    echo "[1/6] Megatron-LM ($SM, $NAME)"
    prepare_mcore
    echo '[2/6] System tools'
    system_tools
    echo '[3/6] Python and virtualenv'
    environment
    echo '[4/6] NCCL, Torch, TE with NCCL-EP, Apex'
    build_stack
    echo '[5/6] Bridge, Megatron-Core and extensions'
    install_framework
    install_extensions
    echo '[6/6] Latest stable Transformers and import checks'
    pip_target --upgrade-package transformers transformers
    verify_stack
    printf 'Ready. Run: source %q\n' "$TARGET/bin/activate"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    main "$@"
fi
