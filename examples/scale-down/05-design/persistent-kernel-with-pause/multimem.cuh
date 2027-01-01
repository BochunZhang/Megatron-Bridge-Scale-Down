// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "persistent.cuh"

namespace persistent_pause {
// Each CTA stripes the shard in Unroll x 16 bytes per worker, with a partial final round.
template<unsigned Threads, unsigned Unroll, bool Fast = true>
struct MultimemTransfer {
  using Layout = Stripe<Threads - 32, Unroll>;
  size_t packs;
  uint4 *local, *multi;
  int rank;
  bool rs;
  __host__ __device__ size_t rounds(unsigned block, unsigned blocks) const {
    return Layout::rounds(packs, block, blocks);
  }
  __device__ void transfer(uint64_t round, unsigned t, unsigned workers) const {
    const size_t base = Layout::offset(round, blockIdx.x, gridDim.x);
    const size_t offset = base + t;
    if constexpr (Fast) {
      // Issue independent loads before consuming any of them. Keep partial
      // stripes on the original guarded path and never prefetch past a stop.
      if (base + Layout::Tile <= packs) {
        uint4 values[Unroll];
        uint4* remote = multi + rank * packs + offset;
        if (rs) {
          #pragma unroll
          for (int i = 0; i < Unroll; ++i) {
            uint4& v = values[i];
            asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(remote + i * workers) : "memory");
          }
          #pragma unroll
          for (int i = 0; i < Unroll; ++i) local[offset + i * workers] = values[i];
        } else {
          #pragma unroll
          for (int i = 0; i < Unroll; ++i) values[i] = local[offset + i * workers];
          #pragma unroll
          for (int i = 0; i < Unroll; ++i) {
            const uint4 v = values[i];
            asm volatile("multimem.st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(remote + i * workers), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
          }
        }
        return;
      }
    }
    #pragma unroll
    for (int i = 0; i < Unroll; ++i) {
      const size_t j = offset + i * workers;
      if (j >= packs) break;
      uint4* addr = multi + rank * packs + j;
      if (rs) {
        uint4 v;
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr) : "memory");
        local[j] = v;
      } else {
        uint4 v = local[j];
        asm volatile("multimem.st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
    }
  }
};

}  // namespace persistent_pause
