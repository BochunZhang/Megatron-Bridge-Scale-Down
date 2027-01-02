// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../05-design/warp-control/team.cuh"
#include "../05-design/persistent-kernel-with-pause/persistent.cuh"
#include <cublas_v2.h>

namespace experiment {
namespace pp = persistent_pause;
enum Scenario { Local=1, Global, Yield };
enum Trial { Solo, Concurrent, Controlled };
constexpr int Side=2048, Count=Side*Side, BroadcastCount=BROADCAST_MIB*1024*1024/4;
struct alignas(128) Shared {
  pp::Requests requests;
  Time mask;
  bool published;
  Time finished;
};
struct Args {
  Shared *state, *mc;
  Control* log;
};

// Match the 01-bitmap controller experiment. The bit is a level signal only,
// never a release/acquire transport for data or checkpoint metadata.
__device__ inline unsigned observe(pp::Control c,bool& published,bool parked) {
  if constexpr (!BITMAP_01) return pp::poll<true>(c,published,parked);
  unsigned local=pp::readCounter(&c.requests->local);
  bool global=pp::readCounter(&c.requests->global)!=0;
  if (!blockIdx.x && global!=published) {
    Time bit=1ull<<c.rank;
    if (global)
      asm volatile("multimem.red.relaxed.sys.global.or.b64 [%0],%1;" :: "l"(c.multicast),"l"(bit) : "memory");
    else
      asm volatile("multimem.red.relaxed.sys.global.and.b64 [%0],%1;" :: "l"(c.multicast),"l"(~bit) : "memory");
    published=global;
  }
  Time mask;
  asm volatile("ld.volatile.global.u64 %0,[%1];" : "=l"(mask) : "l"(c.mask) : "memory");
  return pp::decide(local,global,mask);
}

// One controller per CTA. Only controller zero owns this rank's multicast bit.
// A yield is latched until all workers have checkpointed and the launch exits.
template<bool RS, bool Trace>
__global__ void unified(ncclDevComm_t dev, uint4* local, uint4* multi, Args args, bool restart) {
  __shared__ unsigned action, done;
  const unsigned lane=threadIdx.x%32, warp=threadIdx.x/32;
  if (!threadIdx.x) action=done=0;
  __syncthreads();
  ncclLsaBarrierSession<ncclCoopCta> bar(ncclCoopCta(),dev,ncclTeamTagLsa(),blockIdx.x,true);
  if (!restart) bar.sync(ncclCoopCta(),cuda::memory_order_acquire);
  if (warp==Workers) {
    if (!lane) {
      auto* s=args.state;
      pp::Control control{&s->requests,&s->mask,&args.mc->mask,unsigned(dev.rank),nullptr};
      bool published=blockIdx.x==0 && s->published;
      unsigned prev=pp::Run;
      do {
        unsigned current=observe(control,published,prev==pp::Pause);
        if (current!=prev) {
          Word(action).store(current,cuda::memory_order_release);
          prev=current;
        }
        if (current==pp::Exit) break;
      } while (prev!=pp::Run || Word(done).load(cuda::memory_order_acquire)!=Workers);
      if (!blockIdx.x) s->published=published;
    }
  } else {
    const unsigned id=warp*gridDim.x+blockIdx.x, step=gridDim.x*Workers;
    const unsigned offset=(dev.rank^((dev.rank>>1)&1))*8192u;
    auto& p=args.log->warp[id];
    unsigned next=restart?p.next:id;
    bool resumed=restart;
    if (restart && !lane) p.restart=next;
    while (next<Tiles) {
      transfer<RS>(local,multi,(next+offset)%Tiles);
      next+=step;
      __syncwarp();
      unsigned exitNow=0;
      if (!lane) {
        if constexpr (Trace) {
          if (!restart && next==id+step) atomicAdd(&args.log->ready,1u);
          if (resumed) { p.issued=now(); resumed=false; }
        }
        unsigned a=Word(action).load(cuda::memory_order_acquire);
        if (a!=pp::Run) {
          if constexpr (Trace) p.stopped=now();
          p.next=next;
          while (a==pp::Pause) a=Word(action).load(cuda::memory_order_acquire);
          exitNow=a==pp::Exit;
          if (!exitNow) { p.restart=next; resumed=true; }
        }
      }
      if (__shfl_sync(0xffffffff,exitNow,0)) break;
    }
    if (!lane) {
      if constexpr (Trace) p.total=next;
      Word(done).fetch_add(1,cuda::memory_order_release);
    }
  }
  __syncthreads();
  if (action==pp::Exit) return;
  if (Trace && !threadIdx.x && !blockIdx.x) args.state->finished=now();
  bar.sync(ncclCoopCta(),RS?cuda::memory_order_relaxed:cuda::memory_order_release);
}

__global__ void spin(Args a,int workers,Scenario op,Trial trial) {
  Time t=now();
  while (trial!=Solo && cuda::atomic_ref<unsigned>(a.log->ready).load(cuda::memory_order_relaxed)!=workers)
    if (now()-t>2000000000ull) asm volatile("trap;");
  t=now();
  while (now()-t<DELAY_NS) {}
  a.log->sent=now();
  if (trial!=Controlled) return;
  auto* r=&a.state->requests;
  if (op==Yield) pp::requestYield(r);
  else pp::change(op==Local?&r->local:&r->global,1);
}
__global__ void mark(Control* c) { c->successor=now(); }
__global__ void releaseRequest(Args a,Scenario op,Trial trial) {
  a.log->resume=now();
  if (trial!=Controlled) return;
  auto* r=&a.state->requests;
  if (op==Yield) pp::clearYield(r);
  else pp::change(op==Local?&r->local:&r->global,-1);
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
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < BroadcastCount / 4; j += gridDim.x * blockDim.x) {
    uint4 v = reinterpret_cast<const uint4*>(x)[j];
    asm volatile("multimem.st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(mc + 4 * j), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
}

__global__ void checkForeground(float* y,Scenario op,unsigned* errors) {
  asm volatile("fence.proxy.alias;" ::: "memory");
  float target=op==Global?2.f:op==Local?rsqrtf(1.f+2.5e-7f):4.f*Side;
  for (int j=blockIdx.x*blockDim.x+threadIdx.x;j<(op==Global?BroadcastCount:Count);j+=gridDim.x*blockDim.x)
    if (!(fabsf(y[j]-target)<1.e-5f)) atomicAdd(errors,1u);
}
__global__ void fill(float* x) {
  for (int j=blockIdx.x*blockDim.x+threadIdx.x;j<BroadcastCount;j+=gridDim.x*blockDim.x) x[j]=2.f;
}
constexpr int Pings=32;
constexpr uint64_t Timeout=2000000000ull;
struct alignas(128) Ping {
  uint32_t seq, ack;
  uint64_t peer;
  int64_t lo,hi;
};
__device__ __forceinline__ unsigned get(unsigned* p) {
  unsigned value;
  asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}
__device__ __forceinline__ void put(unsigned* p,unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(p),"r"(v) : "memory");
}

// Every peer timestamp is causally bracketed by two reads of rank 0's timer.
// Use minimum RTT, keeping both endpoints for an uncertainty interval.
__global__ void echo(Ping* p) {
  const uint64_t base=now();
  for(unsigned s=1;s<=Pings;s++) {
    while(get(&p->seq)!=s) if(now()-base>Timeout) asm volatile("trap;");
    *reinterpret_cast<volatile uint64_t*>(&p->peer)=now();
    put(&p->ack,s);
  }
}
__global__ void calibrate(Ping* all) {
  Ping* p=all+blockIdx.x+1;
  uint64_t best=Timeout;
  for(unsigned s=1;s<=Pings;s++) {
    const auto a=now();
    put(&p->seq,s);
    while(get(&p->ack)!=s) if(now()-a>Timeout) asm volatile("trap;");
    const auto b=now();
    const auto t=*reinterpret_cast<volatile uint64_t*>(&p->peer);
    if(b-a<best) {
      best=b-a;
      p->lo=int64_t(a)-int64_t(t);
      p->hi=int64_t(b)-int64_t(t);
    }
  }
}
}  // namespace experiment
