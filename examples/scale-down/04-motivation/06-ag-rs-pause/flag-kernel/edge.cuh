// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

struct FlagEdge {
  uint64_t before, after;
  unsigned hits;
};

// Exactly one writer in a single-thread launch. Neither the caller nor the
// controller uses the request word to publish any other data.
__device__ __forceinline__ void markFlag(unsigned* flag, unsigned value, FlagEdge* edge) {
  uint64_t begin, end;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin) :: "memory");
  asm volatile("st.relaxed.sys.global.u32 [%0],%1;" :: "l"(flag), "r"(value) : "memory");
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end) :: "memory");
  edge->before = begin;
  edge->after = end;
  ++edge->hits;
}
