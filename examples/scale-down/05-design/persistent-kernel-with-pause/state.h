// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace persistent_pause {
constexpr unsigned Yield = 1u << 31;
constexpr unsigned LocalMask = Yield - 1;
enum Action : unsigned { Run, Pause, Exit };

#ifdef __CUDACC__
#define PAUSE_HD __host__ __device__
#else
#define PAUSE_HD
#endif

PAUSE_HD constexpr Action decide(unsigned local, unsigned global, uint64_t mask) {
  return (local & Yield) ? Exit : (local || global || mask) ? Pause : Run;
}

template<unsigned Workers, unsigned Unroll>
struct Stripe {
  static constexpr uint64_t Tile = Workers * Unroll;
  PAUSE_HD static constexpr uint64_t rounds(uint64_t packs, unsigned block, unsigned blocks) {
    return ((packs + Tile - 1) / Tile + blocks - 1 - block) / blocks;
  }
  PAUSE_HD static constexpr uint64_t offset(uint64_t round, unsigned block, unsigned blocks) {
    return (round * blocks + block) * Tile;
  }
};
#undef PAUSE_HD
}  // namespace persistent_pause
