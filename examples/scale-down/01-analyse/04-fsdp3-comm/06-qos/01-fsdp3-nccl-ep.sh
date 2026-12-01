#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Licensed under the Apache License, Version 2.0.

STUDY_FIXED_MODEL=2.4t
STUDY_DEFAULT_GPUS=4
NCCL_DEFAULT_LIB=nccl/nccl-2.32.3/build/lib/libnccl.so.2
# shellcheck source=../05-nccl/nccl_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../05-nccl/nccl_common.sh" "$@"

run_qos_cases 1 --nccl-ep
