// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../persistent-kernel-with-pause/multimem.cuh"
#include <cuda_bf16.h>

namespace experiment {
using namespace persistent_pause;
constexpr int Blocks = 2, Threads = 256, Unroll = PAUSE_UNROLL;
constexpr bool Fast = PAUSE_FAST;
constexpr size_t Shard = 128ull << 20, Packs = Shard / sizeof(uint4);
constexpr int Side = 2048, Count = Side * Side;
enum Mode { Latency, Local, Global, Gemm };

struct alignas(128) Signals {
  Tick mask, ready, ack;
};
struct Trace {
  Tick started, seen, stopped, resumed, done;
  uint64_t checkpoint, restart, total;
  unsigned launches;
};
struct Log {
  Trace cta[Blocks];
  Tick sent, retired, begin, end;
  unsigned localAck, errors;
};
__device__ inline void check(bool ok) {
  if (!ok) asm volatile("trap;");
}
__device__ inline void waitBits(Tick* addr, Tick bits) {
  Tick start = timer();
  while (replica(addr) != bits) check(timer() - start < 2000000000ull);
}

struct Hooks {
  Signals *signals, *mc;
  Log* log;
  int rank, ranks;
  Mode mode;
  __device__ Trace& trace() const { return log->cta[blockIdx.x]; }
  __device__ Tick bit() const { return 1ull << (rank * Blocks + blockIdx.x); }
  __device__ Tick all() const { return (1ull << (ranks * Blocks)) - 1; }
  __device__ void start(uint64_t next) const {
    if (trace().launches++ == 0) {
      check(!next);
      publish(&mc->ready, bit(), true);
      waitBits(&signals->ready, all());
      trace().started = timer();
    } else {
      resumed(next);
    }
  }
  __device__ void seen(Action) const {
    check(!trace().seen);
    trace().seen = timer();
  }
  __device__ void stopped(Action action, uint64_t next) const {
    trace().checkpoint = next;
    trace().stopped = timer();
    if (action == Exit) return;
    if (mode == Global) publish(&mc->ack, bit(), true);
    else atomicOr(&log->localAck, 1u << blockIdx.x);
  }
  __device__ void resumed(uint64_t next) const {
    trace().restart = next;
    trace().resumed = timer();
  }
  __device__ void finished(uint64_t next) const {
    trace().total = next;
    trace().done = timer();
  }
};

using Transfer = MultimemTransfer<Threads, Unroll, Fast>;

__global__ void spinAndSignal(Hooks h, Requests* r, unsigned delayNs) {
  waitBits(&h.signals->ready, h.all());
  Tick start = timer();
  while (timer() - start < delayNs) {}
  h.log->sent = timer();
  if (h.mode == Global) change(&r->global, 1);
  else if (h.mode == Local) change(&r->local, 1);
  else requestYield(r);
}
__global__ void waitPaused(Hooks h) {
  if (h.mode == Global) waitBits(&h.signals->ack, h.all());
  else {
    Tick start = timer();
    while (readCounter(&h.log->localAck) != (1u << Blocks) - 1)
      check(timer() - start < 2000000000ull);
  }
  h.log->begin = timer();
}
__global__ void afterExit(Log* log) {
  log->retired = timer();
  log->begin = timer();
}
__global__ void restore(Mode mode, Requests* r, Log* log) {
  log->end = timer();
  if (mode == Global) change(&r->global, -1);
  else if (mode == Local) change(&r->local, -1);
  else clearYield(r);
}

__global__ void rmsNorm(const float* x, float* y) {
  __shared__ float sum[256];
  const int lane = threadIdx.x;
  const int base = blockIdx.x * Side;
  float squares = 0;
  for (int j = lane; j < Side; j += 256) {
    float v = x[base + j];
    squares += v * v;
  }
  sum[lane] = squares;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (lane < stride) sum[lane] += sum[lane + stride];
    __syncthreads();
  }
  float scale = rsqrtf(sum[0] / Side + 1.e-6f);
  for (int j = lane; j < Side; j += 256) y[base + j] = x[base + j] * scale;
}
__global__ void broadcast(const float* x, float* mc) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < Count / 4; j += gridDim.x * blockDim.x) {
    uint4 v = reinterpret_cast<const uint4*>(x)[j];
    asm volatile("multimem.st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(mc + 4 * j), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
}

__global__ void prepare(__nv_bfloat16* input, size_t n, int rank, float* x) {
  for (size_t j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
    input[j] = __float2bfloat16(float(rank + 1 + j % 13));
    if (j < Count) x[j] = 2.f;
  }
}
__global__ void verify(const __nv_bfloat16* out, size_t n, int rank, int ranks, bool rs,
                       Mode mode, const float* y, Log* log) {
  asm volatile("fence.proxy.alias;" ::: "memory");
  for (size_t j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
    size_t shard = Shard / 2;
    int expected = rs ? ranks * (ranks + 1) / 2 + ranks * ((rank * shard + j) % 13)
                      : 1 + j / shard + (j % shard) % 13;
    if (__bfloat162float(out[j]) != expected) atomicAdd(&log->errors, 1u);
    if (j < Count && (mode == Global || (!rank && mode != Latency))) {
      float target = mode == Global ? 2.f : mode == Local ? rsqrtf(1.f + 2.5e-7f) : 4.f * Side;
      if (!(fabsf(y[j] - target) < 1.e-5f)) atomicAdd(&log->errors, 1u);
    }
  }
}
}  // namespace experiment
