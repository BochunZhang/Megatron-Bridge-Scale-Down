// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#define AGRS_SYNC_CTAS 4
#include "../07-ag-rs-sync/kernel.cuh"

namespace {
constexpr unsigned Workers = Threads / 32, Block = Threads + 32;
constexpr unsigned Window = 256, HoldNs = 500000;
static_assert(Ctas == 4 && Workers == 16 && Steps == 1024);

struct WarpTrace {
    Tick park, resume;
    unsigned step;
};
struct Control {
    unsigned ready, error;
    Tick pre, post, foreground, clear;
    Tick observed[Ctas], released[Ctas];
    WarpTrace worker[Ctas][Workers];
};

__device__ __forceinline__ Tick timestamp() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

// All 64 local warps have issued at least one tile before starting the delay.
// No payload is published through flag. The ready counter is independent.
template<bool Tail>
__global__ void waitWorkers(Control* c, unsigned* flag, unsigned delay) {
    Tick start = timestamp();
    while (atomicAdd(&c->ready, 0u) != Ctas * Workers) {
        if (timestamp() - start > 1000000000ull) {
            c->error = 1;
            return;
        }
        __nanosleep(128);
    }
    start = timestamp();
    while (timestamp() - start < delay) {}
    Tick pre = timestamp();
    if constexpr (Tail) {
        asm volatile("st.relaxed.sys.global.u32 [%0],%1;" :: "l"(flag), "r"(1u) : "memory");
        c->post = timestamp();
    }
    c->pre = pre;
}

__global__ void foreground(Control* c) {
    Tick start = timestamp();
    c->foreground = start;
    while (timestamp() - start < HoldNs) {}
    c->clear = timestamp();
}

template<bool Trace>
__device__ __forceinline__ void controlLoop(unsigned* flag, unsigned busy, unsigned done, Control* c) {
    unsigned last = 0;
    Tick seen = 0, released = 0;
    while (readProgress<true>(done) != Workers) {
        unsigned value;
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(flag) : "memory");
        if (value != last) {
            if constexpr (Trace) {
                if (value) seen = timestamp();
                else released = timestamp();
            }
            publish<true>(busy, value);
            last = value;
        }
    }
    if constexpr (Trace) {
        c->observed[blockIdx.x] = seen;
        c->released[blockIdx.x] = released;
    }
}

template<bool Ag, bool Trace>
__device__ __forceinline__ void moveTiles(const uint4* src, uint4* dst, unsigned rank,
                                         unsigned barrier, unsigned busy, unsigned stop, Control* c) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    #pragma unroll 1
    for (unsigned i = 0; i < Steps; ++i) {
        const unsigned tile = tileIndex(rank, blockIdx.x, warp % Pairs, i);
        const unsigned base = tile * (Tile / sizeof(uint4)) + lane;
        uint4 v[8];
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) v[j] = readPack<Ag>(src + base + j * 32);

        __syncwarp();
        if (!lane) {
            // AG chooses for BOTH warps before its release arrival. The step
            // tag lets a lagging RS ignore a decision for the following tile.
            // Neither leader can reach i+2 until both have completed i.
            bool park = false;
            if constexpr (Ag) {
                park = readProgress<true>(busy) != 0;
                if (park) publish<true>(stop, i + 1);
            }
            arrive<false>(barrier);
            waitPhase<false>(barrier, i & 1);
            if constexpr (!Ag) park = readProgress<true>(stop) == i + 1;
            if (park) {
                Tick t = 0;
                if constexpr (Trace) t = timestamp();
                while (readProgress<true>(busy)) {}
                if constexpr (Trace) c->worker[blockIdx.x][warp] = {t, timestamp(), i + 1};
            }
        }
        __syncwarp();
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) writePack<Ag>(dst + base + j * 32, v[j]);
        if constexpr (Trace) {
            if (i == 0) {
                __syncwarp();
                if (!lane) atomicAdd(&c->ready, 1u);
            }
        }
    }
}

template<bool Trace>
__global__ __launch_bounds__(Block, 1)
void controlled(ncclDevComm_t dev, const uint4* agIn, uint4* agMc, const uint4* rsMc, uint4* rsOut,
                unsigned* flag, Control* c) {
    __shared__ Tick barrier[Pairs];
    __shared__ unsigned busy, done, stop[Pairs];
    const unsigned tid = threadIdx.x, id = (tid / 32) % Pairs;
    if (tid < Pairs) {
        asm volatile("mbarrier.init.shared.b64 [%0],2;" :: "r"(smem(&barrier[tid])) : "memory");
        stop[tid] = 0;
    }
    if (!tid) busy = done = 0;
    __syncthreads();
    ncclLsaBarrierSession<ncclCoopCta> group(ncclCoopCta(), dev, ncclTeamTagLsa(), blockIdx.x, true);
    group.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
    if (tid < Threads) {
        const unsigned offset = dev.rank * (Bytes / sizeof(uint4));
        if (tid < Pairs * 32)
            moveTiles<true, Trace>(agIn, agMc + offset, dev.rank, smem(&barrier[id]),
                                    smem(&busy), smem(&stop[id]), c);
        else
            moveTiles<false, Trace>(rsMc + offset, rsOut, dev.rank, smem(&barrier[id]),
                                     smem(&busy), smem(&stop[id]), c);
        __syncwarp();
        if (tid % 32 == 0) atomicAdd(&done, 1u);
    } else if (tid == Threads) {
        controlLoop<Trace>(flag, smem(&busy), smem(&done), c);
    }
    __syncthreads();
    if (tid < Pairs)
        asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(smem(&barrier[tid])) : "memory");
    group.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
}
}  // namespace
