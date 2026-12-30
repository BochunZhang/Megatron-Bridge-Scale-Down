// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>

// A standalone, one-thread foreground communication time surrogate.
// It receives only timestamp destinations. No flag pointer, calls or hooks.
extern "C" __global__ void pausePlaceholder(uint64_t* begin, uint64_t* end) {
  uint64_t start, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start) :: "memory");
  *begin = start;
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  } while (t - start < 500000ull);
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  *end = t;
}
