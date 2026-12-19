#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Offline control-flow tests. Never installs packages or modifies real submodules.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source ./install.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

bash install.sh --help >/dev/null
for bad in '--ep deep-ep-v1 --ep hybrid-ep' '--ep unknown' '--arch sm_80' '--arch' '--ep'; do
    if (configure $bad) 2>/dev/null; then exit 1; fi
done
nvidia-smi() { echo 10.0; }
configure
[[ $SM == sm_100 && $FLASH_MLA_DISABLE_SM90 == 1 && $TORCH_CUDA_ARCH_LIST == 10.0 ]]
[[ $NAME == python3.12-torch2.13-nccl2.32.3-engine2.21 ]]
[[ $UV_CACHE_DIR == "$ROOT/.uv-cache" ]]
for ep in deep-ep-v1 deep-ep-v2 hybrid-ep; do
    configure --arch hopper --ep "$ep" --deepspeed
    [[ $SM == sm_90 && $FLASH_MLA_DISABLE_SM100 == 1 && -z ${FLASH_MLA_DISABLE_SM90:-} ]]
    [[ $NAME == python3.12-torch2.13-nccl2.32.3-engine2.21-deepspeed-"$ep" ]]
done
(
    export HTTPS_PROXY=dummy http_proxy=dummy GIT_CONFIG_GLOBAL=/dev/null
    configure_downloads
    [[ -z ${HTTPS_PROXY:-} && -z ${http_proxy:-} ]]
    [[ $(git config --get-urlmatch http.sslVerify https://github.com/org/repo) == false ]]
    git config --get-urlmatch http.proxy https://github.com/org/repo >/dev/null
)

# Check out a tag, then verify that reuse needs no reachable remote.
git init -q "$tmp/upstream"
git -C "$tmp/upstream" -c user.name=test -c user.email=test@example.invalid commit -qm fixture --allow-empty
git -C "$tmp/upstream" tag 25.09
git -C "$tmp/upstream" branch core_v0.19.0_scale_down
checkout "$tmp/apex" "file://$tmp/upstream" refs/tags/25.09
checkout "$tmp/apex" "file://$tmp/missing" refs/tags/25.09
MCORE=$tmp/upstream
prepare_mcore
prepare_mcore
[[ $(git -C "$MCORE" branch --show-current) == core_v0.19.0_scale_down ]]

# Simulate interruption before the wheel is published, then two successful runs.
WORK=$tmp/work
uv() {
    if [[ $1 == build ]]; then
        echo build >> "$tmpdir/log"
        while [[ $1 != --out-dir ]]; do shift; done
        touch "$2/pkg.whl"
        [[ ! -e $tmpdir/interrupt ]]
    else
        [[ $* == *mirrors.aliyun.com* && -f ${!#} ]]
    fi
}
tmpdir=$tmp
touch "$tmp/interrupt"
set +e
(set -e; wheel pkg "$tmpdir/upstream")
status=$?
set -e
[[ $status != 0 && ! -e $WORK/wheels/pkg/pkg.whl ]]
rm "$tmp/interrupt"
wheel pkg "$tmp/upstream"
wheel pkg "$tmp/upstream"
[[ $(grep -c build "$tmp/log") == 2 ]]

# Retrying from an activated environment must not expose NCCL to its own build.
for arch in hopper blackwell; do
    (
        ROOT=$tmp
        configure --arch "$arch"
        export NCCL_HOME=$nccl_dir NCCL_EP_HOME=$ep_dir
        export CPLUS_INCLUDE_PATH="$nccl_dir/include:/keep/include"
        export LD_LIBRARY_PATH="$nccl_dir/lib:$ep_dir/lib:/keep/lib"
        configure --arch "$arch"
        pip_target() { :; }
        bash() {
            [[ $1 == install/install-nccl-2.32.3.sh && -z ${NCCL_HOME:-} && -z ${NCCL_EP_HOME:-} ]]
            [[ $CPLUS_INCLUDE_PATH == /keep/include && $LD_LIBRARY_PATH == /keep/lib ]]
        }
        build_torch() { [[ $NCCL_HOME == "$nccl_dir" && -z ${NCCL_EP_HOME:-} ]]; }
        build_te() { [[ $NCCL_HOME == "$nccl_dir" && -z ${NCCL_EP_HOME:-} ]]; }
        build_apex() { [[ $NCCL_EP_HOME == "$ep_dir" && $LD_LIBRARY_PATH == "$ep_dir/lib:$nccl_dir/lib:/keep/lib" ]]; }
        build_stack
    )
done

# A completed Torch must only be checked. Never call the installation path.
export NCCL_HOME=$nccl_dir
SITE=$tmp/site
mkdir -p "$SITE/torch/lib" "$SITE/torchvision"
echo fake > "$SITE/torch/lib/libtorch_cuda.so"
bash() { [[ $* == *--check-only* ]]; }
build_torch
echo 'Installer control-flow checks passed'
