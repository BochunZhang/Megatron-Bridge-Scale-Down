#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.

# Print the common GPU model and count as two tab-separated fields.
set -euo pipefail

inventory=$(nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader) || exit 1
gpu_model=""
gpu_count=0
visible="${CUDA_VISIBLE_DEVICES-}"
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    gpu_id='([0-9]+|GPU-[0-9a-fA-F-]+)'
    if [[ ! "${visible}" =~ ^${gpu_id}(,${gpu_id})*$ ]]; then
        printf 'Expected CUDA_VISIBLE_DEVICES to list GPU indices or UUIDs, got %q\n' "${visible}" >&2
        exit 2
    fi
fi

while IFS=, read -r index uuid name; do
    [[ -n "${name}" ]] || continue
    read -r uuid <<< "${uuid}"
    read -r name <<< "${name}"
    if [[ -n "${visible}" && ",${visible}," != *",${index},"* && ",${visible}," != *",${uuid},"* ]]; then
        continue
    fi
    if [[ -n "${gpu_model}" && "${name}" != "${gpu_model}" ]]; then
        printf 'Expected one GPU model, found %s and %s\n' "${gpu_model}" "${name}" >&2
        exit 2
    fi
    gpu_model="${name}"
    gpu_count=$((gpu_count + 1))
done <<< "${inventory}"

if [[ -n "${visible}" ]]; then
    IFS=, read -r -a ids <<< "${visible}"
    if (( gpu_count != ${#ids[@]} )); then
        printf 'CUDA_VISIBLE_DEVICES=%s does not match the GPU inventory from nvidia-smi\n' "${visible}" >&2
        exit 2
    fi
fi
if (( gpu_count == 0 )); then
    printf 'No visible NVIDIA GPUs found\n' >&2
    exit 2
fi
printf '%s\t%d\n' "${gpu_model}" "${gpu_count}"
