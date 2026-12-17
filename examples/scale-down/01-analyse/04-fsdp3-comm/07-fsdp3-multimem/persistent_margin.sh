# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Match MultimemQueue's Hopper default per FSDP group. Serial RS and AG reuse
# the same CTAs, while concurrent RS and AG each have their own set.
set_hopper_persistent_margin() {
    local dp=$1 dual=$2 default_ctas=2 ctas
    [[ "$dp" != 4 ]] || default_ctas=4
    ctas=${NCCL_SYM_CTAS-$default_ctas}
    case "$ctas" in
        1|2|4) ;;
        6|8) [[ "$dual" == false ]] || { echo "Invalid CTA count for overlap" >&2; return 2; } ;;
        *) echo "Invalid NCCL_SYM_CTAS for persistent kernel: $ctas" >&2; return 2 ;;
    esac
    [[ "$dual" == false ]] || ctas=$((2 * ctas))
    export NVTE_BWD_LAYERNORM_SM_MARGIN="$ctas"
}
