#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

exec bash "$(dirname "${BASH_SOURCE[0]}")/scripts/run_single_sm_gemm_pause.sh" hopper "$@"
