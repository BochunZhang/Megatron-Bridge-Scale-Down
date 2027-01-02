// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#define AGRS_SYNC_CTAS 4
#include "../04-motivation/07-ag-rs-sync/kernel.cuh"

namespace experiment {
constexpr int PairWorkers = 2 * Pairs;
static_assert(Ctas * PairWorkers <= Workers * MaxBlocks && ::Bytes == Shard);
struct Duplex {
  uint4 *rsFull, *rsMc, *rsOut;
  ncclWindow_t window;
  cudaGraphExec_t graphs[4];
};
Duplex duplex[N];

void allocateDuplex() {
  each([](Rank&, int i) {
    NCCL(ncclMemAlloc((void**)&duplex[i].rsFull, N * Shard));
    CUDA(cudaMalloc(&duplex[i].rsOut, Shard));
  });
  group([](Rank& r, int i) {
    auto& d = duplex[i];
    NCCL(ncclCommWindowRegister(r.comm, d.rsFull, N * Shard, &d.window, NCCL_WIN_COLL_SYMMETRIC));
  });
  each([](Rank& r, int i) {
    auto& d = duplex[i];
    NCCL(ncclGetMultimemDevicePointer(d.window, 0, r.dev.lsaMultimem, (void**)&d.rsMc));
    REQUIRE(d.rsMc);
  });
}
void freeDuplex() {
  each([](Rank& r, int i) {
    NCCL(ncclCommWindowDeregister(r.comm, duplex[i].window));
    NCCL(ncclMemFree(duplex[i].rsFull));
    CUDA(cudaFree(duplex[i].rsOut));
  });
}
void rsData(Rank& r, int i, bool verify) {
  auto& d = duplex[i];
  if (!verify) CUDA(cudaMemsetAsync(d.rsOut, 0, Shard, r.bg));
  data<<<512,256,0,r.bg>>>((__nv_bfloat16*)(verify ? d.rsOut : d.rsFull), i, true, verify, &r.c->errors);
}

// Read both directions before either store. The AG leader decides for both
// warps. A slot cannot be reused until its peer has crossed the next phase.
template<bool Ag, bool Trace>
__device__ __forceinline__ void pairedTiles(const uint4* src, uint4* dst, unsigned rank,
    unsigned barrier, unsigned* decisions, unsigned& action, Control* log, bool restart) {
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  auto& p = log->warp[blockIdx.x * PairWorkers + warp];
  const unsigned start = restart ? p.next : 0;
  bool resumed = restart;
  if (!lane && restart) p.restart = start;
  unsigned i = start;
  for (; i < Steps; ++i) {
    const unsigned base = tileIndex(rank, blockIdx.x, warp % Pairs, i) * 256 + lane;
    uint4 v[8];
    #pragma unroll
    for (int j=0; j<8; ++j) v[j] = readPack<Ag>(src + base + 32*j);
    __syncwarp();
    unsigned leave = 0;
    if (!lane) {
      // On relaunch the new mbarrier always starts with parity zero.
      unsigned phase = (i - start) & 1;
      if constexpr (Ag)
        Word(decisions[phase]).store(Word(action).load(cuda::memory_order_acquire), cuda::memory_order_relaxed);
      arrive<false>(barrier);
      waitPhase<false>(barrier, phase);
      unsigned a = Word(decisions[phase]).load(cuda::memory_order_relaxed);
      if (a == pp::Pause) {
        if constexpr (Trace) { p.stopped = now(); p.next = i; }
        while ((a = Word(action).load(cuda::memory_order_acquire)) == pp::Pause) {}
        if constexpr (Trace) { p.restart = i; resumed = true; }
      }
      leave = a == pp::Exit;
    }
    leave = __shfl_sync(0xffffffff, leave, 0);
    #pragma unroll
    for (int j=0; j<8; ++j) writePack<Ag>(dst + base + 32*j, v[j]);
    if constexpr (Trace) {
      __syncwarp();
      if (!lane) {
        if (!i && !restart) atomicAdd(&log->ready, 1u);
        if (resumed) { p.issued = now(); resumed = false; }
      }
    }
    if (leave) {
      // Finish this tile; no live register payload crosses the launch.
      ++i;
      if (!lane) { p.stopped = now(); p.next = i; }
      break;
    }
  }
  if (!lane && Trace) p.total = i;
}

template<bool Trace>
__global__ __launch_bounds__(544,1)
void pairedControl(ncclDevComm_t dev, uint4* agIn, uint4* agMc, uint4* rsMc, uint4* rsOut,
                   Args args, bool restart) {
  __shared__ Time barrier[Pairs];
  __shared__ unsigned decisions[Pairs][2], action, done;
  unsigned tid = threadIdx.x, pair = (tid / 32) % Pairs;
  if (tid < Pairs)
    asm volatile("mbarrier.init.shared.b64 [%0],2;" :: "r"(smem(&barrier[tid])) : "memory");
  if (!tid) action = done = 0;
  __syncthreads();
  ncclLsaBarrierSession<ncclCoopCta> bar(ncclCoopCta(),dev,ncclTeamTagLsa(),blockIdx.x,true);
  if (!restart) bar.sync(ncclCoopCta(),cuda::memory_order_acq_rel);
  if (tid < Threads) {
    if (tid < Pairs*32)
      pairedTiles<true,Trace>(agIn,agMc,dev.rank,smem(&barrier[pair]),decisions[pair],action,args.log,restart);
    else
      pairedTiles<false,Trace>(rsMc,rsOut,dev.rank,smem(&barrier[pair]),decisions[pair],action,args.log,restart);
    __syncwarp();
    if (!(tid & 31)) Word(done).fetch_add(1,cuda::memory_order_release);
  } else if (tid == Threads) {
    auto* s = args.state;
    pp::Control control{&s->requests,&s->mask,&args.mc->mask,unsigned(dev.rank),nullptr};
    bool published = !blockIdx.x && s->published;
    unsigned prev = pp::Run;
    do {
      unsigned current;
      if constexpr (ISOLATED == 1 || ISOLATED == 3)
        current = pp::decide(pp::readCounter(&s->requests.local),0,0);
      else current = observe(control,published,prev==pp::Pause);
      if (current != prev) {
        Word(action).store(current,cuda::memory_order_release);
        prev = current;
      }
      if (current == pp::Exit) break;
    } while (prev != pp::Run || Word(done).load(cuda::memory_order_acquire) != PairWorkers);
    if (!blockIdx.x) s->published = published;
  }
  __syncthreads();
  if (tid < Pairs)
    asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(smem(&barrier[tid])) : "memory");
  if (action == pp::Exit) return;
  if (Trace && !tid && !blockIdx.x) args.state->finished = now();
  bar.sync(ncclCoopCta(),cuda::memory_order_acq_rel);
}

template<bool Trace> void launchPair(Rank& r, int i, Args a, bool restart) {
  auto& d = duplex[i];
  pairedControl<Trace><<<Ctas,544,0,r.bg>>>(r.dev,r.local,r.multi,d.rsMc+i*Shard/16,d.rsOut,a,restart);
}
__global__ void hold() {
  Time start = now();
  while (now()-start < 100000) {}
}
} // namespace experiment
