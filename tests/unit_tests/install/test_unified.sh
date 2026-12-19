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
(
    ROOT="$tmp/bridge checkout"
    configure --arch hopper
    mkdir -p "$TARGET/bin" "$ROOT/.install/bin"
    touch "$TARGET/bin/python" "$ROOT/.install/bin/"{python,uv}
    chmod +x "$TARGET/bin/python" "$ROOT/.install/bin/"{python,uv}
    cat > "$TARGET/bin/activate" <<'FIXTURE'
deactivate() {
    if [[ -n ${_OLD_VIRTUAL_PATH:-} ]]; then
        PATH=$_OLD_VIRTUAL_PATH
        unset _OLD_VIRTUAL_PATH
    fi
}
deactivate
_OLD_VIRTUAL_PATH=$PATH
export VIRTUAL_ENV="$TARGET" PATH="$TARGET/bin:$PATH"
# Scale-Down environment
FIXTURE
    touch "$TARGET/bin/scale-down.env"
    configure_uv_path
    configure_uv_path
    [[ $(grep -c '^# Scale-Down uv PATH$' "$TARGET/bin/activate") == 1 ]]
    before=$PATH
    source "$TARGET/bin/activate"
    source "$TARGET/bin/activate"
    source "$TARGET/bin/scale-down.env"
    [[ $PATH == "$TARGET/bin:$ROOT/.install/bin:$before" ]]
    [[ $(command -v python) == "$TARGET/bin/python" ]]
    [[ $(command -v uv) == "$ROOT/.install/bin/uv" ]]
    deactivate
    [[ $PATH == "$before" ]]
)
for ep in deep-ep-v1 deep-ep-v2 hybrid-ep; do
    configure --arch hopper --ep "$ep" --deepspeed
    [[ $SM == sm_90 && $FLASH_MLA_DISABLE_SM100 == 1 && -z ${FLASH_MLA_DISABLE_SM90:-} ]]
    [[ $NAME == python3.12-torch2.13-nccl2.32.3-engine2.21-deepspeed-"$ep" ]]
done
(
    export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=test.keep GIT_CONFIG_VALUE_0=yes
    configure_downloads
    initial_path=$PATH
    for step in {1..6}; do
        export HTTPS_PROXY=dummy http_proxy=dummy ALL_PROXY=dummy PIP_PROXY=dummy
        export GIT_CONFIG_VALUE_1=dummy GIT_CONFIG_VALUE_2=dummy GIT_CONFIG_VALUE_3=true
        begin_step "$step" >/dev/null
        [[ -z ${HTTPS_PROXY:-}${http_proxy:-}${ALL_PROXY:-}${PIP_PROXY:-} ]]
        [[ $PATH == "$initial_path" && $GIT_CONFIG_COUNT == 4 ]]
        [[ $(git config test.keep) == yes ]]
        [[ $(git config --get-urlmatch http.sslVerify https://github.com/org/repo) == false ]]
        [[ -z $GIT_CONFIG_VALUE_1 && -z $GIT_CONFIG_VALUE_2 ]]
    done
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

# Exercise wheel selection without contacting either index or compiling CUDA.
for scenario in installed cached aliyun nvidia source broken; do
    (
        WORK=$tmp/$scenario
        mkdir -p "$WORK/wheels/nvrx"
        if [[ $scenario == cached ]]; then touch "$WORK/wheels/nvrx/test.whl"; fi
        PY=false
        calls=
        ready=no
        if [[ $scenario == installed ]]; then ready=yes; fi
        nvrx_ready() { [[ $ready == yes ]]; }
        locked_nvrx_wheel() {
            if [[ $scenario != source ]]; then echo 'https://pypi.nvidia.com/test.whl'; fi
        }
        checkout() { calls+=git; }
        build_wheel() { calls+=build; touch "$WORK/wheels/nvrx/source.whl"; }
        pip_target() {
            [[ $* == *--no-deps* ]] || exit 1
            case ${!#} in
                */source.whl) calls+=source; ready=yes ;;
                https://*) calls+=nvidia; [[ $scenario == nvidia ]] || return 1; ready=yes ;;
                */test.whl) calls+=cached; ready=yes ;;
                nvidia-resiliency-ext==0.6.0)
                    calls+=aliyun
                    [[ $* == *--only-binary* ]] || exit 1
                    if [[ $scenario == broken ]]; then return 0; fi
                    [[ $scenario == aliyun ]] || return 1
                    ready=yes ;;
                *) exit 1 ;;
            esac
        }
        install_nvrx
        install_nvrx
        case $scenario in
            installed) [[ -z $calls ]] ;;
            cached|aliyun) [[ $calls == "$scenario" ]] ;;
            nvidia) [[ $calls == aliyunnvidia ]] ;;
            source) [[ $calls == aliyungitbuildsource ]] ;;
            broken) [[ $calls == aliyunnvidiagitbuildsource ]] ;;
        esac
    )
done
echo 'NVRx fallback checks passed'

# Simulate git failures without network requests or real backoff delays.
(
    mkdir -p "$tmp/bin"
    cat > "$tmp/bin/git" <<'MOCK'
#!/usr/bin/env bash
if [[ $1 != status ]]; then
    [[ -z ${HTTPS_PROXY:-}${http_proxy:-} ]] || exit 91
    [[ -z $GIT_CONFIG_VALUE_0 && -z $GIT_CONFIG_VALUE_1 && $GIT_CONFIG_VALUE_2 == false ]] || exit 92
    if [[ ! -s $LOG.calls ]]; then
        [[ $GIT_CONFIG_COUNT == 3 && $GIT_HTTP_LOW_SPEED_LIMIT == 0 && $GIT_HTTP_LOW_SPEED_TIME == 999999 ]] || exit 93
    else
        [[ $GIT_CONFIG_COUNT == 6 && -z ${GIT_HTTP_LOW_SPEED_LIMIT+x}${GIT_HTTP_LOW_SPEED_TIME+x} ]] || exit 94
        [[ $GIT_CONFIG_KEY_3 == http.version && $GIT_CONFIG_VALUE_3 == HTTP/1.1 ]] || exit 95
        [[ $GIT_CONFIG_KEY_4 == http.lowSpeedLimit && $GIT_CONFIG_VALUE_4 == 1024 ]] || exit 96
        [[ $GIT_CONFIG_KEY_5 == http.lowSpeedTime && $GIT_CONFIG_VALUE_5 == 120 ]] || exit 97
    fi
fi
echo "$*" >> "$LOG.calls"
if (( $(wc -l < "$LOG.calls") <= FAILURES )); then exit "$STATUS"; fi
echo fetched
MOCK
    cat > "$tmp/bin/sleep" <<'MOCK'
#!/usr/bin/env bash
echo "$1" >> "$LOG.delays"
MOCK
    chmod +x "$tmp/bin/git" "$tmp/bin/sleep"
    export PATH="$tmp/bin:$PATH" STATUS=128 FAILURES=5
    configure_downloads
    [[ $UV_HTTP_RETRIES == 5 ]]
    # Simulate a third-party child process replacing the installer's network settings.
    export HTTPS_PROXY=dummy http_proxy=dummy GIT_CONFIG_COUNT=0
    export GIT_HTTP_LOW_SPEED_LIMIT=0 GIT_HTTP_LOW_SPEED_TIME=999999
    for action in submodule fetch clone; do
        export LOG=$tmp/$action
        case $action in
            submodule) args=(-C "torch source" submodule update --init --recursive) ;;
            fetch) args=(-c protocol.version=2 fetch --force origin) ;;
            clone) args=(clone --depth 1 repo dest) ;;
        esac
        # Like uv, launch git in a child process via PATH.
        env git "${args[@]}" > "$LOG.out" 2> "$LOG.err"
        [[ $(cat "$LOG.out") == fetched && $(wc -l < "$LOG.calls") -eq 6 ]]
        [[ $(cat "$LOG.delays") == $'5\n10\n20\n40\n60' ]]
        [[ $(grep -c $'\033\\[31m.*retry' "$LOG.err") == 5 ]]
        grep -q 'retry 1/5' "$LOG.err"
        grep -q 'retry 5/5' "$LOG.err"
    done
    export LOG=$tmp/exhausted FAILURES=10
    rc=0
    git fetch origin 2>"$LOG.err" || rc=$?
    [[ $rc == 128 && $(wc -l < "$LOG.calls") -eq 6 ]]
    grep -q 'after 5 retries' "$LOG.err"
    export LOG=$tmp/query
    git status -- fetch || [[ $? == 128 ]]
    [[ $(wc -l < "$LOG.calls") -eq 1 && ! -e $LOG.delays ]]
    export LOG=$tmp/interrupt-test STATUS=130
    git fetch origin 2>"$LOG.err" || [[ $? == 130 ]]
    [[ $(wc -l < "$LOG.calls") -eq 1 && ! -e $LOG.delays ]]
)
echo 'Git retry checks passed'
