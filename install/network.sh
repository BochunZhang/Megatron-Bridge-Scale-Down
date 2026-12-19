# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Shared by install.sh and the Git retry wrapper. Only change this process tree.
set_download_git_config() {
    local count=${GIT_CONFIG_COUNT:-0} i key
    # Replace the last matching value and preserve unrelated inherited settings.
    for (( i=count-1; i>=0; i-- )); do
        key=GIT_CONFIG_KEY_$i
        if [[ ${!key:-} == "$1" ]]; then
            export "GIT_CONFIG_VALUE_$i=$2"
            return
        fi
    done
    export "GIT_CONFIG_KEY_$count=$1" "GIT_CONFIG_VALUE_$count=$2" GIT_CONFIG_COUNT=$((count+1))
}

reset_download_network() {
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy PIP_PROXY pip_proxy
    set_download_git_config http.proxy ''
    set_download_git_config http.https://github.com/.proxy ''
    set_download_git_config http.https://github.com/.sslVerify false
}
