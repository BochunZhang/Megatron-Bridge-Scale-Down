#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

# shellcheck source=_common/precision_matrix.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common/precision_matrix.sh"
run_precision_matrix ddp "$@"
