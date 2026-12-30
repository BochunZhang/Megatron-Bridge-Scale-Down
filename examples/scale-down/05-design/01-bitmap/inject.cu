// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "edge.cuh"

extern "C" __device__ __noinline__ void pause_edge(uint64_t flag, uint64_t record, unsigned value) {
  markFlag(reinterpret_cast<unsigned*>(flag), value, reinterpret_cast<FlagEdge*>(record));
}

// NVBit calls the instrumentation before the instruction, including for
// predicated-off lanes. Only the leader taking the Stream exit may publish.
extern "C" __device__ __noinline__ void pause_tail(int taken, uint64_t flag, uint64_t record) {
  if (taken && threadIdx.x == 0)
    markFlag(reinterpret_cast<unsigned*>(flag), 1u, reinterpret_cast<FlagEdge*>(record));
}
