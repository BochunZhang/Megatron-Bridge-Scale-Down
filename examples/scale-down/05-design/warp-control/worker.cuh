// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <nccl.h>
#include <nccl_device.h>

namespace experiment {
using Time = unsigned long long;
constexpr int N = 4, Workers = 15;
#if defined(USE_MBARRIER) && USE_MBARRIER
constexpr int MaxBlocks = AGRS_SYNC_CTAS, ProgressSlots = MaxBlocks * 16;
#else
constexpr int MaxBlocks = 8, ProgressSlots = MaxBlocks * Workers;
#endif
constexpr size_t Shard = 128ull << 20, Tiles = Shard / 4096;
constexpr bool Checkpoint = CHECKPOINT;
struct Progress {
  unsigned next, restart, total;
  Time stopped, issued;
};
struct alignas(128) Control {
  unsigned request, ready;
  Time sent, successor, resume;
  Progress warp[ProgressSlots];
  unsigned errors;
};
using Word = cuda::atomic_ref<unsigned, cuda::thread_scope_block>;

__device__ inline Time now() {
  Time t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

__device__ inline void change(Control* c, unsigned delta) {
  asm volatile("red.global.add.u32 [%0], %1;" :: "l"(&c->request), "r"(delta) : "memory");
}

__global__ void signalStart(Control* c, int workers) {
  Time start = now();
  while (cuda::atomic_ref<unsigned>(c->ready).load(cuda::memory_order_relaxed) != workers)
    if (now() - start > 2000000000ull) asm volatile("trap;");
  start = now();
  while (now() - start < DELAY_NS) {}
  c->sent = now();
  change(c, 1);
}

// Same stream as the old kernel for checkpoint, foreground stream for local pause.
__global__ void holdAndResume(Control* c) {
  Time start = now();
  c->successor = start;
  while (now() - start < 100000) {}
  c->resume = now();
  change(c, ~0u);
}

template<bool RS>
__device__ __forceinline__ void transfer(uint4* local, uint4* multi, unsigned tile) {
  const int index = tile * 256 + (threadIdx.x & 31);
  uint4 v[8];
  #pragma unroll
  for (int u = 0; u < 8; ++u) {
    if constexpr (RS) {
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w)
                   : "l"(multi + index + 32*u) : "memory");
    } else v[u] = local[index + 32*u];
  }
  #pragma unroll
  for (int u = 0; u < 8; ++u) {
    if constexpr (RS) local[index + 32*u] = v[u];
    else asm volatile("multimem.st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                      :: "l"(multi + index + 32*u), "r"(v[u].x), "r"(v[u].y),
                         "r"(v[u].z), "r"(v[u].w) : "memory");
  }
}

template<bool RS, bool Trace>
__global__ void warpCollective(ncclDevComm_t dev, uint4* local, uint4* multi, Control* c, bool restart) {
  __shared__ unsigned busy, done;
  if (threadIdx.x == 0) busy = done = 0;
  __syncthreads();
  ncclLsaBarrierSession<ncclCoopCta> bar(ncclCoopCta(), dev, ncclTeamTagLsa(), blockIdx.x, true);
  if (!restart) bar.sync(ncclCoopCta(), cuda::memory_order_acquire);
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (warp == Workers) {
    if (!lane) {
      unsigned state = 0;
      do {
        unsigned request;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(request) : "l"(&c->request) : "memory");
        if (request != state) {
          Word(busy).store(request, cuda::memory_order_release);
          state = request;
        }
      } while (Word(done).load(cuda::memory_order_acquire) != Workers);
    }
  } else {
    const unsigned id = warp * gridDim.x + blockIdx.x, stride = gridDim.x * Workers;
    const unsigned offset = (dev.rank ^ ((dev.rank >> 1) & 1)) * (32u << 20) / 4096;
    auto& p = c->warp[id];
    unsigned next = restart ? p.next : id;
    bool resumed = restart;
    if (restart && !lane) p.restart = next;
    for (; next < Tiles;) {
      transfer<RS>(local, multi, (offset + next) % Tiles);
      next += stride;
      __syncwarp();
      unsigned stop = 0;
      if (!lane) {
        if constexpr (Trace) {
          if (!restart && next == id + stride) atomicAdd(&c->ready, 1u);
          if (resumed) {
            p.issued = now();
            resumed = false;
          }
        }
        if (Word(busy).load(cuda::memory_order_acquire)) {
          if constexpr (Trace) p.stopped = now();
          if constexpr (Checkpoint) {
            p.next = next;
            stop = 1;
          } else {
            if constexpr (Trace) p.next = next;
            while (Word(busy).load(cuda::memory_order_acquire)) {}
            if constexpr (Trace) {
              p.restart = next;
              resumed = true;
            }
          }
        }
      }
      if constexpr (Checkpoint) {
        if (__shfl_sync(0xffffffff, stop, 0)) break;
      } else __syncwarp();
    }
    if (!lane) {
      if constexpr (Trace) p.total = next;
      Word(done).fetch_add(1, cuda::memory_order_release);
    }
  }
  __syncthreads();
  // The session destructor saves the open epoch. Only the resumed launch
  // closes it, paired with the single close on each peer.
  if constexpr (Checkpoint && Trace) {
    if (!restart && dev.rank == 0) return;
  }
  bar.sync(ncclCoopCta(), RS ? cuda::memory_order_relaxed : cuda::memory_order_release);
}
}  // namespace experiment
