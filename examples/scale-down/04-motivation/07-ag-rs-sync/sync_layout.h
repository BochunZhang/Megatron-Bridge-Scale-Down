// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifndef AGRS_SYNC_CTAS
#define AGRS_SYNC_CTAS 1
#endif

namespace {
constexpr unsigned Ctas = AGRS_SYNC_CTAS;
constexpr unsigned Pairs = 8, Threads = Pairs * 64, Tile = 4096, Bytes = 128u << 20;
constexpr unsigned Steps = Bytes / (Tile * Pairs * Ctas);
constexpr unsigned Stride = 32, Points = Steps / Stride;
#if defined(USE_MBARRIER) && USE_MBARRIER
static_assert(Ctas >= 1 && Ctas <= 32);
#else
static_assert(Ctas == 1 || Ctas == 4);
static_assert(Steps * Ctas * Pairs * Tile == Bytes && Steps % Stride == 0);

#endif

// Each CTA owns eight adjacent tiles per step. Distribute the final
// incomplete stripe without splitting a pair or changing the shard size.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr unsigned stepsForCta(unsigned cta) {
    return Steps + (cta < (Bytes / (Tile * Pairs)) % Ctas);
}

// Stripe one rank's shard across CTAs. Both warps in a pair use the same tile.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr unsigned tileIndex(unsigned rank, unsigned cta, unsigned pair, unsigned step) {
    const unsigned shift = (rank ^ ((rank >> 1) & 1)) * ((32u << 20) / Tile);
    return (shift + (step * Ctas + cta) * Pairs + pair) % (Bytes / Tile);
}
}  // namespace
