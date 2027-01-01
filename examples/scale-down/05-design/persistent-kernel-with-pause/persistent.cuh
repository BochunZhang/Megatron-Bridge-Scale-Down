// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include "state.h"

namespace persistent_pause {
using Tick = unsigned long long;

// One writer owns the yield bit. Balanced holds may overlap in either domain.
struct alignas(128) Requests {
  unsigned local, global;
};
static_assert(sizeof(unsigned) == 4);

__device__ inline void change(unsigned* counter, int delta) {
  asm volatile("red.global.add.u32 [%0], %1;" :: "l"(counter), "r"(unsigned(delta)) : "memory");
}
__device__ inline void requestYield(Requests* r) { atomicOr(&r->local, Yield); }
__device__ inline void clearYield(Requests* r) { atomicAnd(&r->local, LocalMask); }

__device__ inline unsigned readCounter(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ inline Tick timer() {
  Tick t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

// Same multicast OR/AND and alias ordering as the bitmap experiment.
// Never use these alias fences to order a local counter update.
__device__ inline void publish(Tick* multicast, Tick bit, bool on) {
  asm volatile("fence.proxy.alias;" ::: "memory");
  if (on)
    asm volatile("multimem.red.release.sys.global.or.b64 [%0], %1;" :: "l"(multicast), "l"(bit) : "memory");
  else
    asm volatile("multimem.red.release.sys.global.and.b64 [%0], %1;" :: "l"(multicast), "l"(~bit) : "memory");
  asm volatile("fence.proxy.alias;" ::: "memory");
}
__device__ inline Tick replica(const Tick* p) {
  Tick v;
  asm volatile("fence.proxy.alias;" ::: "memory");
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

struct Cursor {
  uint64_t next;
  bool published;
};
struct Control {
  Requests* requests;
  Tick *mask, *multicast;
  unsigned rank;
  Cursor* cursors;  // zero on first launch, one per CTA
};

struct NoHooks {
  __device__ void start(uint64_t) const {}
  __device__ void seen(Action) const {}
  __device__ void stopped(Action, uint64_t) const {}
  __device__ void resumed(uint64_t) const {}
  __device__ void finished(uint64_t) const {}
};
template<bool Parallel>
__device__ inline Action poll(Control c, bool& published, bool parked) {
  // No payload is acquired on the running fast path. Read all three
  // independent control words before branching. On a nonzero replica or
  // while parked, take the original acquire path, including on resume.
  Tick hint = 0;
  if constexpr (Parallel) {
    asm volatile("fence.proxy.alias;" ::: "memory");
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(hint) : "l"(c.mask) : "memory");
  }
  const unsigned local = readCounter(&c.requests->local);
  const bool global = readCounter(&c.requests->global) != 0;
  if (blockIdx.x == 0 && published != global) {
    publish(c.multicast, 1ull << c.rank, global);
    published = global;
  }
  if constexpr (Parallel) {
    if (!parked && !hint) return decide(local, global, 0);
  }
  return decide(local, global, (local || global) ? 0 : replica(c.mask));
}

// Task is immutable across launches. A round belongs to exactly one CTA.
// Warp zero polls concurrently with the other warps' current transfer.
// Hooks are called by the controller only and may be empty in production.
template<bool Fast = true, bool Parallel = false, class Task, class Hooks>
__global__ void persistentKernelWithPause(Control c, Task task, Hooks hooks) {
  __shared__ Action slots[Fast ? 2 : 1];
  unsigned phase = 0;
  auto& saved = c.cursors[blockIdx.x];
  uint64_t next = saved.next;
  bool published = false;
  if (!threadIdx.x) {
    published = saved.published;
    hooks.start(next);
  }
  bool parked = false;
  bool issue = false;
  for (;;) {
    Action& decision = slots[phase];
    if (!threadIdx.x) {
      decision = poll<Parallel>(c, published, parked);
      if (decision == Exit || (decision == Pause && !parked)) hooks.seen(decision);
    } else if (threadIdx.x >= 32 && issue) {
      task.transfer(next, threadIdx.x - 32, blockDim.x - 32);
    }
    __syncthreads();
    if (issue) ++next;
    const Action action = decision;
    if (action != Run && (!parked || action == Exit)) {
      // Drain the last issued round before reporting quiescence.
      __threadfence_system();
      __syncthreads();
      if (!threadIdx.x) {
        saved = {next, published};
        hooks.stopped(action, next);
      }
      if (action == Exit) return;
      parked = true;
    }
    if (action == Run) {
      if (parked && !threadIdx.x) hooks.resumed(next);
      parked = false;
      if (next == task.rounds(blockIdx.x, gridDim.x)) {
        if (!threadIdx.x) {
          saved = {next, published};
          hooks.finished(next);
        }
        return;
      }
    }
    issue = action == Run;
    // The intervening round's barrier protects reuse even while parked.
    if constexpr (Fast) phase ^= 1;
    else __syncthreads();
  }
}
}  // namespace persistent_pause
