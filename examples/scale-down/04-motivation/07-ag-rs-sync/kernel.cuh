// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

namespace {
using Bf = __nv_bfloat16;
using Tick = unsigned long long;
constexpr unsigned Pairs = 8, Threads = Pairs * 64, Tile = 4096, Bytes = 128u << 20;
constexpr unsigned Elems = Bytes / sizeof(Bf), Steps = Bytes / (Tile * Pairs);
constexpr unsigned Stride = 32, Points = Steps / Stride;
static_assert(Steps == 4096 && Steps % Stride == 0);
struct Samples { Tick t[2 * Pairs][Points]; };
enum Mode { Raw, Pause, Observe, Counter, Dual, Asym, End, Loads, Cross, Split };

__device__ __forceinline__ unsigned smem(void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

template<bool Relaxed>
__device__ __forceinline__ void arrive(unsigned b) {
    if constexpr (Relaxed)
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(b) : "memory");
    else
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(b) : "memory");
}

template<bool Relaxed>
__device__ __forceinline__ void waitPhase(unsigned b, unsigned phase) {
    unsigned ok;
    do {
        if constexpr (Relaxed)
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64 p,[%1],%2;"
                         " selp.u32 %0,1,0,p; }" : "=r"(ok) : "r"(b), "r"(phase) : "memory");
        else
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2;"
                         " selp.u32 %0,1,0,p; }" : "=r"(ok) : "r"(b), "r"(phase) : "memory");
    } while (!ok);
}

template<bool Relaxed>
__device__ __forceinline__ unsigned readProgress(unsigned p) {
    unsigned v;
    if constexpr (Relaxed)
        asm volatile("ld.relaxed.cta.shared.u32 %0,[%1];" : "=r"(v) : "r"(p) : "memory");
    else
        asm volatile("ld.acquire.cta.shared.u32 %0,[%1];" : "=r"(v) : "r"(p) : "memory");
    return v;
}

template<bool Relaxed>
__device__ __forceinline__ void publish(unsigned p, unsigned v) {
    if constexpr (Relaxed)
        asm volatile("st.relaxed.cta.shared.u32 [%0],%1;" :: "r"(p), "r"(v) : "memory");
    else
        asm volatile("st.release.cta.shared.u32 [%0],%1;" :: "r"(p), "r"(v) : "memory");
}

template<bool Ag>
__device__ __forceinline__ uint4 readPack(const uint4* p) {
    uint4 v;
    if constexpr (Ag)
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory");
    else
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3},[%4];"
                     : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory");
    return v;
}

template<bool Ag>
__device__ __forceinline__ void writePack(uint4* p, uint4 v) {
    if constexpr (Ag)
        asm volatile("multimem.st.global.v4.f32 [%0],{%1,%2,%3,%4};"
                     :: "l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w) : "memory");
    else
        asm volatile("st.global.v4.b32 [%0],{%1,%2,%3,%4};"
                     :: "l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w) : "memory");
}

// The two leaders track phase parity separately. No CTA barriers in the loop.
template<bool Ag, Mode M, bool Relaxed, bool Trace>
__device__ __forceinline__ void transfer(const uint4* src, uint4* dst, unsigned rank, unsigned param,
                                         unsigned ready, unsigned ack, unsigned progress, Samples* log) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned shift = (rank ^ ((rank >> 1) & 1)) * ((32u << 20) / Tile);
    unsigned limit = param;
    #pragma unroll 1
    for (unsigned i = 0; i < Steps; ++i) {
        const unsigned tile = (shift + i * Pairs + warp % Pairs) % (Bytes / Tile);
        const unsigned base = tile * (Tile / sizeof(uint4)) + lane;
        uint4 v[8];
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) v[j] = readPack<Ag>(src + base + j * 32);

        if constexpr (M == Loads || (M == Cross && !Ag) || M == Split ||
                      (Ag && (M == Asym || M == Dual || M == Observe || M == Counter))) {
            __syncwarp();
            if (!lane) {
                if constexpr (M == Loads || M == Cross) {
                    arrive<Relaxed>(ready);
                    waitPhase<Relaxed>(ready, i & 1);
                } else if constexpr (M == Observe) {
                    (void)readProgress<Relaxed>(progress);
                } else if constexpr (M == Counter) {
                    while (i >= limit) limit = readProgress<Relaxed>(progress) + param;
                } else if (i) {
                    // Asym/Dual start with one credit. Split waits for the last tile.
                    if constexpr (M == Asym) arrive<Relaxed>(ready);
                    waitPhase<Relaxed>(ready, (i - 1) & 1);
                    if constexpr (M == Dual) arrive<Relaxed>(ack);
                }
            }
            __syncwarp();
        }

        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) writePack<Ag>(dst + base + j * 32, v[j]);
        if constexpr (Trace) {
            if (!lane && (i + 1) % Stride == 0) {
                Tick t;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
                log->t[warp][i / Stride] = t;
            }
        }
        if constexpr (M == Pause && Ag) {
            const Tick start = clock64();
            while (clock64() - start < param) {}
        }
        if constexpr ((M == Cross && Ag) || M == End || M == Split ||
                      (!Ag && (M == Asym || M == Dual || M == Observe || M == Counter))) {
            __syncwarp();
            if (!lane) {
                if constexpr (M == End || M == Cross) {
                    if ((i + 1) % param == 0) {
                        arrive<Relaxed>(ready);
                        waitPhase<Relaxed>(ready, (i / param) & 1);
                    }
                } else if constexpr (M == Split) {
                    arrive<Relaxed>(ready);
                    if (i + 1 == Steps) waitPhase<Relaxed>(ready, i & 1);
                } else if constexpr (M == Counter || M == Observe) {
                    publish<Relaxed>(progress, i + 1);
                } else {
                    // RS works on the next tile before waiting. Drain the last ACK.
                    if (i) waitPhase<Relaxed>(M == Dual ? ack : ready, (i - 1) & 1);
                    if (i + 1 < Steps) arrive<Relaxed>(ready);
                }
            }
            __syncwarp();
        }
    }
}

template<Mode M, bool Relaxed, bool Trace>
__global__ __launch_bounds__(Threads, 1)
void syncPair(ncclDevComm_t dev, const uint4* agIn, uint4* agMc, const uint4* rsMc, uint4* rsOut,
              unsigned param, Samples* samples) {
    __shared__ Tick ready[Pairs], ack[Pairs];
    __shared__ unsigned progress[Pairs];
    unsigned tid = threadIdx.x, id = (tid / 32) % Pairs;
    constexpr bool useBarrier = M != Raw && M != Pause && M != Counter && M != Observe;
    if (tid < Pairs) {
        if constexpr (useBarrier) {
            asm volatile("mbarrier.init.shared.b64 [%0],%1;" :: "r"(smem(&ready[tid])), "r"(M == Dual ? 1u : 2u) : "memory");
            if constexpr (M == Dual)
                asm volatile("mbarrier.init.shared.b64 [%0],1;" :: "r"(smem(&ack[tid])) : "memory");
        } else if constexpr (M == Counter || M == Observe) progress[tid] = 0;
    }
    __syncthreads();
    ncclLsaBarrierSession<ncclCoopCta> group(ncclCoopCta(), dev, ncclTeamTagLsa(), 0, true);
    group.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
    const unsigned offset = dev.rank * (Bytes / sizeof(uint4));
    if (tid < 32 * Pairs)
        transfer<true,M,Relaxed,Trace>(agIn, agMc + offset, dev.rank, param,
                                       smem(&ready[id]), smem(&ack[id]), smem(&progress[id]), samples);
    else
        transfer<false,M,Relaxed,Trace>(rsMc + offset, rsOut, dev.rank, param,
                                        smem(&ready[id]), smem(&ack[id]), smem(&progress[id]), samples);
    __syncthreads();
    if constexpr (useBarrier) {
        if (tid < Pairs) {
            asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(smem(&ready[tid])) : "memory");
            if constexpr (M == Dual)
                asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(smem(&ack[tid])) : "memory");
        }
    }
    group.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
}
}  // namespace
