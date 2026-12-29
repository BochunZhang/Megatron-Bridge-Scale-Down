// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Single-process, peer-clock calibrated test of the actual persistent Plan.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cuda_bf16.h>
#include <nccl.h>
#include <nccl_device.h>
#include "multimem_control.h"
#include <algorithm>
#include <array>
#include <ctime>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int ncclMultimemProbeVersion();
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x); std::exit(2); } } while (0)
#define CUDA(x) do { auto err_=(x); if(err_!=cudaSuccess) { std::fprintf(stderr,"CUDA %d %s: %s\n",__LINE__,#x,cudaGetErrorString(err_)); std::exit(3); } } while(0)
#define NCCL(x) do { auto err_=(x); if(err_!=ncclSuccess) { std::fprintf(stderr,"NCCL %d %s: %s\n",__LINE__,#x,ncclGetErrorString(err_)); std::exit(4); } } while(0)

namespace {
#ifndef BITMAP_GPUS
#define BITMAP_GPUS 8
#endif
constexpr int N=BITMAP_GPUS, W=16, Samples=60, Pings=32;
static_assert(N==4 || N==8);
constexpr size_t Bytes=128ull<<20, Elements=Bytes/2;
constexpr uint64_t Timeout=1000000000ull;
constexpr int Delays[]={0,512,1536,2816,5632,8192,16384};
constexpr int SmokeSamples=12;
struct Policy {
  const char* name;
  unsigned gap;
  bool suspend;
  BitmapRead readMode=BitmapRead::Full;
  bool sparseAbort=false, raw=false;
  bool streamFlag=false;
  bool relaxedRed=false;
};
constexpr Policy Boundary{"poll",BitmapBoundaryOnly,false}, Exit{"exit",BitmapBoundaryOnly,true};
constexpr Policy Continuous{"continuous",0,false}, Periodic{"periodic",1024,false};
using T=__nv_bfloat16;
struct alignas(128) Ping {
  uint32_t seq, ack;
  uint64_t peer;
  int64_t lo,hi;
};
struct Control {
  uint32_t ack[N*W*4],error,jitter;
  uint64_t set[2],allSeen,clear[2];
};
struct Rank {
  ncclComm_t comm;
  ncclDevComm_t dev{};
  ncclWindow_t dataWindow,bitmapWindow;
  T *full,*local;
  uint64_t *bitmap,*multicast;
  uint32_t* flag;
  unsigned *refs,*errors;
  BitmapProbe* probe;
  BitmapSweep* sweep;
  SearchControl* table;
  cudaStream_t stream,control;
  cudaEvent_t event, begin, end;
  void* entries[2];
  cudaGraphExec_t graphs[2][2];
};

__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}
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
__global__ void waitWorkers(Control* c,unsigned expected,bool stamp=false,int workers=W) {
  const auto base=now();
  for(;;) {
    bool ok=true;
    for(int i=threadIdx.x;i<N*workers;i+=blockDim.x) if(get(c->ack+i)!=expected) ok=false;
    if(blockDim.x==32) ok=__all_sync(0xffffffffu,ok);
    if(ok) break;
    bool expired=now()-base>(stamp?10000000000ull:Timeout);
    if(blockDim.x==32) expired=__any_sync(0xffffffffu,expired);
    if(expired) { if(!threadIdx.x) c->error=expected; return; }
    __nanosleep(64);
  }
  if(threadIdx.x) return;
  const auto t=now();
  if(expected==2) c->allSeen=t;
  const auto hold=expected==1 ? c->jitter : 25000u;
  while(now()-t<hold) {}
  if(stamp) c->set[0]=now();
}

// The write is ordered between the last ready timestamp and the first
// foreground timestamp. There is deliberately no pause ACK dependency.
__global__ void foreground(Control* c) {
  const auto start=now();
  c->set[1]=start;
  while(now()-start<500000ull) {}
  c->clear[0]=now();
}

void writeFlag(Rank& r,unsigned value) {
  auto status=cuStreamWriteValue32(r.control,reinterpret_cast<CUdeviceptr>(r.flag),value,0);
  if(status!=CUDA_SUCCESS) {
    const char* message=nullptr;
    cuGetErrorString(status,&message);
    std::fprintf(stderr,"cuStreamWriteValue32(%u): %d %s\n",value,int(status),message?message:"");
    std::exit(3);
  }
}

__device__ int value(int peer, size_t idx, unsigned seed) {
  return 1+((idx*13 + (idx>>11)*7 + peer*5 + seed)%17);
}
template<bool Verify>
__global__ void data(T* full,T* local,int rank,bool rs,unsigned seed,unsigned* error) {
  const size_t n=Elements*((rs!=Verify)?N:1);
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
    if constexpr (!Verify) {
      (rs?full:local)[i]=__float2bfloat16(float(value(rank,i,seed)));
    } else {
      int want=0;
      if(rs) {
        for(int peer=0;peer<N;peer++) want+=value(peer,rank*Elements+i,seed);
      } else {
        want=value(i/Elements,i%Elements,seed);
      }
      if(__bfloat162float((rs?local:full)[i])!=float(want)) atomicAdd(error,1u);
    }
  }
}

using Team=std::array<Rank,N>;
void sync(Team& team) {
  for(int i=0;i<N;i++) { CUDA(cudaSetDevice(i)); CUDA(cudaStreamSynchronize(team[i].stream)); }
}
std::array<Ping,N> clocks(Team& team, Ping* p) {
  CUDA(cudaSetDevice(0));
  CUDA(cudaMemsetAsync(p,0,N*sizeof(Ping),team[0].stream));
  CUDA(cudaStreamSynchronize(team[0].stream));
  for(int i=1;i<N;i++) {
    CUDA(cudaSetDevice(i));
    echo<<<1,1,0,team[i].stream>>>(p+i);
    CUDA(cudaGetLastError());
  }
  CUDA(cudaSetDevice(0));
  calibrate<<<N-1,1,0,team[0].stream>>>(p);
  CUDA(cudaGetLastError());
  std::array<Ping,N> result{};
  CUDA(cudaMemcpyAsync(result.data(),p,sizeof(result),cudaMemcpyDeviceToHost,team[0].stream));
  sync(team);
  for(int i=1;i<N;++i) CHECK(result[i].hi>result[i].lo && result[i].hi-result[i].lo<Timeout);
  return result;
}

void capture(Rank& r,int rank,bool rs,bool trigger,Control* control,size_t window,int ctas) {
  const size_t bytes=ncclMultimemPlanEntrySize();
  void* host;
  CUDA(cudaMallocHost(&host,bytes));
  ncclMultimemPlanTask_t task{{rs?r.full:r.local,rs?r.local:r.full,Elements,ncclBfloat16,ncclSum,
                                rs?ncclMultimemRS:ncclMultimemAG},0,0};
  cudaGraph_t graph{};
  CUDA(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal));
  NCCL(ncclMultimemPlanRecordFirst(r.comm,&r.dev,ctas,0,&task,1,host,r.entries[rs],bytes,
                                   r.stream,0,0,r.event));
  cudaStreamCaptureStatus status;
  cudaGraph_t source{};
  unsigned long long captureId=0;
  const cudaGraphNode_t* deps=nullptr;
  size_t count=0;
  CUDA(cudaStreamGetCaptureInfo(r.stream,&status,&captureId,&source,&deps,nullptr,&count));
  CHECK(status==cudaStreamCaptureStatusActive && count==1);
  auto kernel=*deps;
  if(trigger && rank==0) {
    CUDA(cudaStreamWaitEvent(r.control,r.event));
    waitWorkers<<<1,1,0,r.control>>>(control,1);
    CUDA(cudaGetLastError());
    NCCL(ncclMultimemForegroundTimed(r.comm,r.bitmap,r.refs,1,r.control,control->set));
    waitWorkers<<<1,1,0,r.control>>>(control,2);
    CUDA(cudaGetLastError());
    NCCL(ncclMultimemForegroundTimed(r.comm,r.bitmap,r.refs,0,r.control,control->clear));
    CUDA(cudaEventRecord(r.event,r.control));
    CUDA(cudaStreamWaitEvent(r.stream,r.event));
  }
  CUDA(cudaStreamEndCapture(r.stream,&graph));
  CHECK(graph==source);
  cudaGraphNodeType type;
  CUDA(cudaGraphNodeGetType(kernel,&type));
  CHECK(type==cudaGraphNodeTypeKernel);
  CUDA_KERNEL_NODE_PARAMS params{};
  CHECK(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(kernel),&params)==CUDA_SUCCESS);
  CHECK(params.gridDimX==ctas && params.blockDimX==512);
  cudaKernelNodeAttrValue cluster{};
  CUDA(cudaGraphKernelNodeGetAttribute(kernel,cudaKernelNodeAttributeClusterDimension,&cluster));
  CHECK(cluster.clusterDim.x==ctas);
  cudaKernelNodeAttrValue attr{};
  attr.accessPolicyWindow={r.bitmap,window,1.0f,cudaAccessPropertyPersisting,cudaAccessPropertyNormal};
  CUDA(cudaGraphKernelNodeSetAttribute(kernel,cudaKernelNodeAttributeAccessPolicyWindow,&attr));
  cudaKernelNodeAttrValue readback{};
  CUDA(cudaGraphKernelNodeGetAttribute(kernel,cudaKernelNodeAttributeAccessPolicyWindow,&readback));
  auto a=readback.accessPolicyWindow;
  CHECK(a.base_ptr==r.bitmap && a.num_bytes==window && a.hitRatio==1.0f && a.hitProp==cudaAccessPropertyPersisting);
  CUDA(cudaGraphInstantiate(&r.graphs[rs][trigger],graph,0));
  CUDA(cudaGraphDestroy(graph));
  CUDA(cudaMemcpy(r.entries[rs],host,bytes,cudaMemcpyHostToDevice));
  CUDA(cudaFreeHost(host));
  NCCL(ncclMultimemPlanSetControls(r.entries[rs],bytes,r.table,1,r.stream));
}

void initialize(Team& team,Control*& control,Ping*& clock,bool streamFlag,int sweepCtas) {
  const int ctas=sweepCtas?sweepCtas:1;
  const size_t window=streamFlag?256:128;
  int devices=0;
  CUDA(cudaGetDeviceCount(&devices));
  CHECK(devices==N && ncclMultimemProbeVersion()==9);
  for(int i=0;i<N;++i) {
    CUDA(cudaSetDevice(i));
    cudaDeviceProp props{};
    CUDA(cudaGetDeviceProperties(&props,i));
    if(sweepCtas) {
      std::printf("DEVICE_UUID %d ",i);
      for(auto x:props.uuid.bytes) std::printf("%02x",unsigned(uint8_t(x)));
      std::puts("");
    }
#ifdef BITMAP_GB200
    CHECK(props.major==10 && props.minor==0 && std::strstr(props.name,"GB200"));
#else
    CHECK(std::strstr(props.name,"H800"));
#endif
    CHECK(props.persistingL2CacheMaxSize>0 && props.accessPolicyMaxWindowSize>=window);
    const size_t request=std::min<size_t>(props.persistingL2CacheMaxSize,1u<<20);
    CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,request));
    size_t actual;
    CUDA(cudaDeviceGetLimit(&actual,cudaLimitPersistingL2CacheSize));
    CHECK(actual>=window);
    std::printf("rank=%d device=%s l2_set_aside=%zu access_window=%zu hit_ratio=1\n",i,props.name,actual,window);
    if(i) {
      auto status=cudaDeviceEnablePeerAccess(0,0);
      if(status==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(); else CUDA(status);
    }
  }
  CUDA(cudaSetDevice(0));
  CUDA(cudaMalloc(&control,sizeof(Control)));
  CUDA(cudaMalloc(&clock,N*sizeof(Ping)));
  ncclComm_t comms[N];
  NCCL(ncclCommInitAll(comms,N,nullptr));
  for(int i=0;i<N;i++) {
    CUDA(cudaSetDevice(i));
    Rank& r=team[i];
    r.comm=comms[i];
    CUDA(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&r.control,cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&r.event,cudaEventDisableTiming));
    CUDA(cudaEventCreate(&r.begin));
    CUDA(cudaEventCreate(&r.end));
    CUDA(cudaMalloc(&r.local,Bytes));
    CUDA(cudaMalloc(&r.refs,sizeof(unsigned)));
    CUDA(cudaMalloc(&r.errors,sizeof(unsigned)));
    CUDA(cudaMalloc(&r.probe,sizeof(BitmapProbe)));
    if(sweepCtas) CUDA(cudaMalloc(&r.sweep,sizeof(BitmapSweep)));
    CUDA(cudaMalloc(&r.table,sizeof(SearchControl)));
    CUDA(cudaMemsetAsync(r.refs,0,sizeof(unsigned),r.stream));
    NCCL(ncclMemAlloc((void**)&r.full,N*Bytes));
    NCCL(ncclMemAlloc((void**)&r.bitmap,4096));
    CHECK(!(uintptr_t(r.bitmap)%128));
    CUDA(cudaMemsetAsync(r.bitmap,0,4096,r.stream));
    SearchControl row{};
    row.replica=r.bitmap;
    if(streamFlag) {
      r.flag=reinterpret_cast<uint32_t*>(r.bitmap+16);
      row.marker=r.flag;
    }
    row.fastCycles=sweepCtas?BitmapWarpMode:BitmapProbeMode;
    row.regions=reinterpret_cast<const SearchRegion*>(r.probe);
    row.shardBytes=Bytes;
    CUDA(cudaMemcpy(r.table,&row,sizeof(row),cudaMemcpyHostToDevice));
    for(auto& entry:r.entries) CUDA(cudaMalloc(&entry,ncclMultimemPlanEntrySize()));
  }
  sync(team);
  NCCL(ncclGroupStart());
  for(int i=0;i<N;i++) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    NCCL(ncclCommWindowRegister(r.comm,r.full,N*Bytes,&r.dataWindow,NCCL_WIN_COLL_SYMMETRIC));
    NCCL(ncclCommWindowRegister(r.comm,r.bitmap,4096,&r.bitmapWindow,NCCL_WIN_COLL_SYMMETRIC));
  }
  NCCL(ncclGroupEnd());
  ncclDevCommRequirements req= NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.lsaMultimem=true;
  req.lsaBarrierCount=ctas;
  NCCL(ncclGroupStart());
  for(int i=0;i<N;i++) {
    CUDA(cudaSetDevice(i));
    NCCL(ncclDevCommCreate(team[i].comm,&req,&team[i].dev));
  }
  NCCL(ncclGroupEnd());
  for(int i=0;i<N;i++) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    if(streamFlag) NCCL(ncclGetMultimemDevicePointer(r.bitmapWindow,0,r.dev.lsaMultimem,(void**)&r.multicast));
    for(bool rs:{false,true}) for(bool trigger:{false,true}) {
      if(streamFlag && trigger) continue;
      capture(r,i,rs,trigger,control,window,ctas);
    }
  }
}

void replay(Team& team, bool rs, bool trigger, bool timed=false,Control* request=nullptr,int sweepWorkers=0) {
  for(int i=N-1;i>=0;--i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    if(timed) CUDA(cudaEventRecord(r.begin,r.stream));
    CUDA(cudaGraphLaunch(r.graphs[rs][trigger],r.stream));
    if(timed) CUDA(cudaEventRecord(r.end,r.stream));
  }
  if(request) {
    auto& r=team[0];
    CUDA(cudaSetDevice(0));
    waitWorkers<<<1,sweepWorkers?32:1,0,r.control>>>(request,1,true,sweepWorkers?sweepWorkers:W);
    CUDA(cudaGetLastError());
    writeFlag(r,1);
    foreground<<<1,1,0,r.control>>>(request);
    CUDA(cudaGetLastError());
    writeFlag(r,0);
    CUDA(cudaStreamSynchronize(r.control));
  }
  sync(team);
}

struct SweepCase {
  int ctas, warps;
  BitmapRoute route;
  bool t50=false;
};

void trial(Team& team,Control* device,Ping* clock,FILE* out,int repeat,bool rs,unsigned cycles,
           Policy policy,unsigned jitter,unsigned seed,bool trigger,bool timed=false,const SweepCase* sweep=nullptr) {
  const bool suspend=policy.suspend;
  CHECK(trigger || !suspend);
  CHECK(!trigger || policy.readMode==BitmapRead::Full);
  CHECK(!timed || (!trigger && !suspend && (policy.streamFlag || policy.gap==BitmapBoundaryOnly)));
  CHECK(timed || (!policy.sparseAbort && !policy.raw));
  Control c{};
  c.jitter=jitter;
  CUDA(cudaSetDevice(0));
  CUDA(cudaMemcpy(device,&c,sizeof(c),cudaMemcpyHostToDevice));
  std::array<BitmapProbe,N> history{};
  const int workers=sweep?sweep->ctas*sweep->warps:W;
  for(int i=0;i<N;++i) {
    auto& r=team[i];
    CUDA(cudaSetDevice(i));
    auto& probe=history[i];
    probe.suspend=suspend;
    probe.pollGap=policy.gap;
    probe.readMode=policy.readMode;
    probe.relaxedRed=policy.relaxedRed;
    CHECK(!policy.relaxedRed || (sweep && sweep->t50 && policy.readMode==BitmapRead::VolatileNoFence));
    probe.sparseAbort=policy.sparseAbort;
    if(policy.streamFlag) {
      CHECK(!trigger && !suspend && r.multicast && policy.gap==0 && !policy.raw && !policy.sparseAbort);
      probe.multicast=r.multicast;
      probe.bit=uint64_t(1)<<i;
    }
    if(timed || policy.streamFlag) {
      // The captured kernel reads the Plan descriptor on every replay.
      NCCL(ncclMultimemPlanSetControls(r.entries[rs],ncclMultimemPlanEntrySize(),
                                       policy.raw?nullptr:r.table,1,r.stream));
      CUDA(cudaMemsetAsync(r.table,0,2*sizeof(uint64_t),r.stream));
    }
    probe.acknowledgements=device->ack+i*workers;
    if(sweep) {
      BitmapSweep cfg{};
      cfg.route=sweep->route;
      cfg.warps=sweep->warps;
      cfg.trace=timed?0u:(sweep->t50?2u:1u);
      cfg.tiles=Bytes/4096;
      probe.sweep=r.sweep;
      CUDA(cudaMemcpy(r.sweep,&cfg,sizeof(cfg),cudaMemcpyHostToDevice));
    }
    CUDA(cudaMemcpy(r.probe,&probe,sizeof(probe),cudaMemcpyHostToDevice));
    CUDA(cudaMemsetAsync(r.errors,0,sizeof(unsigned),r.stream));
    NCCL(ncclMultimemPlanSetPauses(r.entries[rs],ncclMultimemPlanEntrySize(),&cycles,1,r.stream));
    CUDA(cudaMemsetAsync(rs?r.local:r.full,0xff,rs?Bytes:N*Bytes,r.stream));
    data<false><<<2048,256,0,r.stream>>>(r.full,r.local,i,rs,seed,r.errors);
    CUDA(cudaGetLastError());
  }
  sync(team);
  auto pre=clocks(team,clock);
  const bool publish=policy.streamFlag && !timed;
  replay(team,rs,trigger,timed,publish?device:nullptr,sweep?workers:0);
  auto post=clocks(team,clock);
  CUDA(cudaSetDevice(0));
  CUDA(cudaMemcpy(&c,device,sizeof(c),cudaMemcpyDeviceToHost));
  if(c.error) std::fprintf(stderr,"Worker handshake timeout phase=%u op=%s cycles=%u repeat=%d\n",c.error,rs?"rs":"ag",cycles,repeat);
  if(publish) {
    CHECK(!c.error && c.set[0] && c.set[0]<=c.set[1] && c.set[1]+500000<=c.clear[0]);
  } else if(trigger) {
    CHECK(c.error==0 && c.set[0]<=c.set[1] && c.set[1]<=c.allSeen && c.allSeen+25000<=c.clear[0]);
  } else {
    CHECK(!c.error && !c.set[0] && !c.allSeen && !c.clear[0]);
  }
  SearchControl first[N]{};
  for(int i=0;i<N;++i) {
    auto& r=team[i];
    CUDA(cudaSetDevice(i));
    CUDA(cudaMemcpy(first+i,r.table,sizeof(SearchControl),cudaMemcpyDeviceToHost));
    uint64_t mask=~0ull;
    unsigned refs=1;
    CUDA(cudaMemcpy(&mask,r.bitmap,sizeof(mask),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&refs,r.refs,sizeof(refs),cudaMemcpyDeviceToHost));
    CHECK(!mask && !refs);
    if(policy.streamFlag) {
      unsigned flag=1;
      CUDA(cudaMemcpy(&flag,r.flag,sizeof(flag),cudaMemcpyDeviceToHost));
      CHECK(!flag);
    }
    if(suspend) {
      CUDA(cudaMemcpy(&history[i],r.probe,sizeof(BitmapProbe),cudaMemcpyDeviceToHost));
      for(auto& w:history[i].worker) CHECK(w.parked && !w.resumed && !w.completed && w.nextTile>0 && w.nextTile<w.total);
      history[i].continuation=1;
      // Never copy or rewrite the saved cursors. Only toggle the launch phase.
      CUDA(cudaMemcpy(&r.probe->continuation,&history[i].continuation,sizeof(unsigned),cudaMemcpyHostToDevice));
    }
  }
  if(suspend) replay(team,rs,false);
  for(int i=0;i<N;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    data<true><<<2048,256,0,r.stream>>>(r.full,r.local,i,rs,seed,r.errors);
    CUDA(cudaGetLastError());
  }
  sync(team);
  for(int i=0;i<N;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    unsigned errors=0;
    CUDA(cudaMemcpy(&errors,r.errors,sizeof(errors),cudaMemcpyDeviceToHost));
    if(errors) std::fprintf(stderr,"Wrong output rank=%d op=%s cycles=%u repeat=%d errors=%u\n",i,rs?"rs":"ag",cycles,repeat,errors);
    CHECK(errors==0);
    auto& probe=history[i];
    CUDA(cudaMemcpy(&probe,r.probe,sizeof(probe),cudaMemcpyDeviceToHost));
    CHECK(probe.relaxedRed==policy.relaxedRed);
    if(sweep) {
      BitmapSweep result{};
      CUDA(cudaMemcpy(&result,r.sweep,sizeof(result),cudaMemcpyDeviceToHost));
      CHECK(result.route==sweep->route && result.warps==sweep->warps && result.trace==(timed?0u:(sweep->t50?2u:1u)));
      CHECK(result.tiles==Bytes/4096 && probe.readMode==policy.readMode && probe.sweep==r.sweep);
      if(timed || i) CHECK(!probe.orStart && !probe.andStart);
      unsigned polls=0,checks=0;
      for(int b=0;b<4;++b) {
        CHECK(bool(result.polls[b])==(b<sweep->ctas && sweep->route==BitmapRoute::Controller));
        polls+=result.polls[b];
      }
      const auto& pub=history[0];
      for(int w=0;w<64;++w) {
        const auto& x=result.worker[w];
        if(w>=workers || sweep->route==BitmapRoute::Raw) {
          CHECK(!x.completed && !x.parked && !x.reads);
          continue;
        }
        const unsigned tiles=1+(result.tiles-1-w)/workers;
        CHECK(x.completed==tiles && !x.abortReads);
        CHECK(sweep->route==BitmapRoute::Clock ? !x.reads : x.reads>=tiles-1);
        checks+=x.reads;
        if(timed) { CHECK(!x.first && !x.parked && !x.resumed); continue; }
        CHECK(x.first);
        if(x.parked) CHECK(x.first<=x.lastIssue && x.total==tiles && x.nextTile==x.resumedTile && x.nextTile<tiles);
        if(repeat>=0 && sweep->t50) std::fprintf(out,"%lu,%lu,",result.publishBegin[w%sweep->ctas],result.publishEnd[w%sweep->ctas]);
        if(repeat>=0) std::fprintf(out,
          "%s,%d,%s,%u,%d,%d,%d,%u,%ld,%ld,%ld,%ld,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%u,%u,%u,%u\n",
          policy.name,sweep->ctas,rs?"rs":"ag",cycles,repeat,i,w,jitter,pre[i].lo,pre[i].hi,post[i].lo,post[i].hi,
          c.set[0],c.set[1],c.clear[0],pub.orStart,pub.orEnd,pub.andStart,pub.andEnd,
          x.lastIssue,x.parked,x.resumed,x.nextIssue,x.nextTile,x.resumedTile,x.completed,x.reads,x.abortReads);
      }
      if(timed) {
        float ms=0;
        CUDA(cudaEventElapsedTime(&ms,r.begin,r.end));
        CHECK(ms>0);
        if(repeat>=0) std::fprintf(out,"%s,%d,%s,%u,%d,%d,%.9g,%u,%u,%u\n",
          policy.name,sweep->ctas,rs?"rs":"ag",cycles,repeat,i,ms,checks,polls,jitter);
      }
      continue;
    }
    if(publish) {
      const auto& pub=history[0];
      CHECK(probe.readMode==policy.readMode && probe.multicast==r.multicast);
      if(i) CHECK(!probe.orStart && !probe.andStart);
      if(!i && pub.orStart) CHECK(c.set[0]<=pub.orStart && pub.orStart<=pub.orEnd &&
                                  pub.orEnd<=pub.andStart && c.clear[0]<=pub.andStart && pub.andStart<=pub.andEnd);
      for(int w=0;w<W;++w) {
        const auto& x=probe.worker[w];
        CHECK(!x.abortReads && x.first && x.completed==Bytes/(4096*W) && x.reads>=x.completed);
        if(x.parked) CHECK(x.first<=x.lastIssue && x.lastIssue<=x.parked && x.parked<x.resumed &&
                           x.resumed<=x.nextIssue && x.nextTile && x.nextTile==x.resumedTile && x.nextTile<x.completed);
        if(repeat>=0) std::fprintf(out,
          "%s,%u,%d,%d,%d,%u,%ld,%ld,%ld,%ld,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%u,%u,%u,%u\n",
          rs?"rs":"ag",cycles,repeat,i,w,jitter,pre[i].lo,pre[i].hi,post[i].lo,post[i].hi,
          c.set[0],c.set[1],c.clear[0],pub.orStart,pub.orEnd,pub.andStart,pub.andEnd,
          x.lastIssue,x.parked,x.resumed,x.nextIssue,x.nextTile,x.resumedTile,x.completed,x.reads,x.abortReads);
      }
      continue;
    }
    if(timed) {
      float ms=0;
      CUDA(cudaEventElapsedTime(&ms,r.begin,r.end));
      CHECK(ms>0);
      CHECK(probe.sparseAbort==policy.sparseAbort && probe.readMode==policy.readMode);
      constexpr unsigned tiles=Bytes/(4096*W);
      for(const auto& x:probe.worker) {
        CHECK(!x.parked && !x.resumed);
        if(policy.raw) {
          CHECK(!x.first && !x.completed && !x.reads && !x.abortReads);
        } else if(policy.streamFlag) {
          CHECK(!probe.orStart && !probe.andStart && !x.abortReads);
          CHECK(x.first && x.completed==tiles && x.reads>=tiles);
        } else {
          const unsigned expected=policy.sparseAbort?tiles/64:tiles;
          if(!x.first || x.completed!=tiles || x.abortReads!=expected)
            std::fprintf(stderr,"rank=%d warp=%td first=%lu completed=%u abortReads=%u expected=%u\n",
                         i,&x-probe.worker,x.first,x.completed,x.abortReads,expected);
          CHECK(x.first && x.completed==tiles && x.abortReads==expected);
          CHECK(x.reads==(policy.readMode==BitmapRead::Clock?0:tiles));
        }
      }
      if(policy.raw) CHECK(!first[i].startNs && !first[i].endNs);
      else CHECK(first[i].endNs>first[i].startNs);
      if(repeat>=0) std::fprintf(out,"%s,%s,%u,%d,%d,%.9g,%lu,%u,%u\n",
        policy.name,rs?"rs":"ag",cycles,repeat,i,ms,first[i].endNs-first[i].startNs,
        probe.worker[0].abortReads,probe.worker[0].reads);
      continue;
    }
    CHECK(probe.pollGap==policy.gap && probe.readMode==policy.readMode && first[i].endNs>first[i].startNs);
    for(int w=0;w<W;++w) {
      const auto& x=probe.worker[w];
      if(!trigger) {
        constexpr unsigned tiles=Bytes/(4096*W);
        CHECK(x.first && x.completed==tiles && !x.parked && !x.resumed);
        if(policy.readMode==BitmapRead::Clock) CHECK(!x.reads);
        else if(!cycles || policy.gap==BitmapBoundaryOnly) CHECK(x.reads==tiles);
        else CHECK(x.reads>=tiles);
        if(repeat>=0) std::fprintf(out,"%s,%s,%u,%d,%d,%d,%lu,%lu,%u\n",
          policy.name,rs?"rs":"ag",cycles,repeat,i,w,first[i].startNs,first[i].endNs,x.reads);
        continue;
      }
      CHECK(x.total==Bytes/(4096*W) && x.completed==x.total && x.nextTile>0 && x.nextTile<x.total);
      CHECK(x.nextTile==x.resumedTile && x.first && x.first<=x.lastIssue && x.lastIssue<=x.parked);
      CHECK(x.parked<x.resumed && x.resumed<=x.nextIssue && x.parked<=first[i].endNs);
      if(repeat>=0) std::fprintf(out,
        "%s,%s,%u,%d,%d,%d,%u,%ld,%ld,%ld,%ld,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%u,%u,%u\n",
        policy.name,rs?"rs":"ag",cycles,repeat,i,w,jitter,pre[i].lo,pre[i].hi,post[i].lo,post[i].hi,
        c.set[0],c.set[1],c.allSeen,c.clear[0],c.clear[1],x.first,x.lastIssue,x.parked,x.resumed,x.nextIssue,
        first[i].endNs,x.nextTile,x.resumedTile,x.completed,x.total);
    }
  }
  CHECK(!std::fflush(out));
}

void warpSweep(Team& team,Control* control,Ping* clock,FILE* events,FILE* flags,int ctas) {
  struct Variant {const char* name; int warps; BitmapRoute route; BitmapRead read;};
  using R=BitmapRoute;
  using B=BitmapRead;
  std::vector<Variant> variants{
    {"raw16",16,R::Raw,B::Clock},{"raw15",15,R::Raw,B::Clock},
    {"clock15",15,R::Clock,B::Clock},{"static15",15,R::StaticShared,B::Clock}
  };
  const char* names[][3]={{"direct16-v1","direct15-v1","shared15-v1"},
                          {"direct16-v2","direct15-v2","shared15-v2"},
                          {"direct16-v3","direct15-v3","shared15-v3"},
                          {"direct16-v4","direct15-v4","shared15-v4"}};
  const B reads[]={B::Full,B::Acquire,B::Volatile,B::VolatileNoFence};
  for(int v=0;v<4;++v) {
    variants.push_back({names[v][0],16,R::Direct,reads[v]});
    variants.push_back({names[v][1],15,R::Direct,reads[v]});
    variants.push_back({names[v][2],15,R::Controller,reads[v]});
  }
  std::mt19937 gen(20261228);
  unsigned seed=0;
  std::array<unsigned,2> delays{0,16384};
  for(int rep=-1;rep<30;++rep) {
    std::shuffle(delays.begin(),delays.end(),gen);
    for(unsigned cycles:delays) {
      const unsigned jitter=10000+gen()%40001;
      const bool rsFirst=(rep+1)%2;
      for(bool rs:{rsFirst,!rsFirst}) {
        std::shuffle(variants.begin(),variants.end(),gen);
        ++seed;
        for(auto item:variants) {
          SweepCase spec{ctas,item.warps,item.route};
          const bool raw=item.route==R::Raw && item.warps==16;
          const Policy policy{item.name,raw?BitmapBoundaryOnly:0u,false,item.read,false,raw,!raw};
          std::printf("TRIAL ctas=%d repeat=%d mode=%s cycles=%u op=%s\n",ctas,rep,item.name,cycles,rs?"rs":"ag");
          trial(team,control,clock,events,rep,rs,cycles,policy,jitter,seed,false,true,&spec);
          if(item.route==R::Direct || item.route==R::Controller)
            trial(team,control,clock,flags,rep,rs,cycles,policy,jitter,seed,false,false,&spec);
        }
      }
    }
    std::printf("VERIFIED repeat=%d ctas=%d\n",rep,ctas);
  }
}
void redSweep(Team& team,Control* control,Ping* clock,FILE* events,FILE* flags,int ctas,int capture) {
  // Selected from job 969896, same pause and jitter for both sides of each pair.
  constexpr unsigned ag[]={1024,4096,7168,10240};
  constexpr unsigned rsPause[]={1024,768,8192,3584};
  const SweepCase shared{ctas,15,BitmapRoute::Controller,true};
  const Policy modes[]={{"shared15-v4",0,false,BitmapRead::VolatileNoFence,false,false,true,false},
                        {"shared15-v5",0,false,BitmapRead::VolatileNoFence,false,false,true,true}};
  CHECK(ctas>=1 && ctas<=4 && capture>=-1 && capture<4);
  for(int rep=-1;rep<(capture<0?60:8);++rep) {
    const int id=rep<0?-1:(capture<0?rep:8*capture+rep);
    std::mt19937 gen(20261229+id);
    const unsigned jitter=250000+gen()%50001;
    if(capture>=0 && rep==0) { CUDA(cudaSetDevice(0)); CUDA(cudaProfilerStart()); }
    const bool rsFirst=(id+1)%2;
    for(bool rs:{rsFirst,!rsFirst}) {
      const unsigned cycles=rs?rsPause[ctas-1]:ag[ctas-1];
      const unsigned seed=gen();
      const int first=((id+1)/2+int(rs))%2;
      for(int index:{first,1-first}) {
        const auto& policy=modes[index];
        std::printf("TRIAL ctas=%d repeat=%d capture=%d cycles=%u op=%s mode=%s\n",
                    ctas,id,capture,cycles,rs?"rs":"ag",policy.name);
        if(capture<0) trial(team,control,clock,events,id,rs,cycles,policy,jitter,seed,false,true,&shared);
        trial(team,control,clock,flags,id,rs,cycles,policy,jitter,seed,false,false,&shared);
      }
    }
    std::printf("VERIFIED repeat=%d ctas=%d capture=%d\n",id,ctas,capture);
  }
  if(capture>=0) { CUDA(cudaSetDevice(0)); CUDA(cudaProfilerStop()); }
}

void t50Sweep(Team& team,Control* control,Ping* clock,FILE* events,FILE* flags,int ctas,int capture,bool wide) {
  const Policy v4{"shared15-v4",0,false,BitmapRead::VolatileNoFence,false,false,true};
  const Policy raw{"raw16",BitmapBoundaryOnly,false,BitmapRead::Clock,false,true};
  const SweepCase shared{ctas,15,BitmapRoute::Controller,true}, baseline{ctas,16,BitmapRoute::Raw,true};
  for(int rep=-1;rep<(capture<0?30:1);++rep) {
    const int id=rep<0?-1:(capture<0?rep:capture);
    std::mt19937 gen(20261229+id);
    std::vector<unsigned> delays{0,256,512,1024,1536,2048,2816,4096,8192,16384};
    if(wide) delays={0,768,1024,3584,4096,4608,5120,6144,7168,8192,9216,10240,11264,12288,14336,16384,20480,24576,32768};
    std::shuffle(delays.begin(),delays.end(),gen);
    const unsigned jitter=250000+gen()%50001;
    if(capture>=0 && rep>=0) { CUDA(cudaSetDevice(0)); CUDA(cudaProfilerStart()); }
    for(unsigned cycles:delays) {
      const bool rsFirst=(id+1)%2;
      for(bool rs:{rsFirst,!rsFirst}) {
        const auto seed=unsigned(gen());
        std::printf("TRIAL ctas=%d repeat=%d capture=%d cycles=%u op=%s\n",ctas,id,capture,cycles,rs?"rs":"ag");
        if(capture<0) {
          if(!cycles) trial(team,control,clock,events,id,rs,0,raw,jitter,seed,false,true,&baseline);
          trial(team,control,clock,events,id,rs,cycles,v4,jitter,seed,false,true,&shared);
        }
        trial(team,control,clock,flags,id,rs,cycles,v4,jitter,seed,false,false,&shared);
      }
    }
    if(capture>=0 && rep>=0) { CUDA(cudaSetDevice(0)); CUDA(cudaProfilerStop()); }
    std::printf("VERIFIED repeat=%d ctas=%d capture=%d\n",id,ctas,capture);
  }
}
} // namespace

int main(int argc,char** argv) {
  const bool wide=argc==5 && !std::strcmp(argv[1],"--t50-wide");
  const bool red=argc==5 && !std::strcmp(argv[1],"--red");
  const bool t50=red || wide || (argc==5 && !std::strcmp(argv[1],"--t50"));
  const bool sweep=t50 || (argc==4 && !std::strcmp(argv[1],"--warp"));
  CHECK(argc==2 || argc==3 || sweep);
  if(sweep) CHECK(std::strlen(argv[3])==1 && *argv[3]>='1' && *argv[3]<='4');
  const int ctas=sweep?*argv[3]-'0':0;
  const bool fence=argc==3 && !std::strcmp(argv[1],"--fence");
  const bool streamFlag=sweep || fence || (argc==3 && !std::strcmp(argv[1],"--flag"));
  const bool timed=argc==3 && !std::strcmp(argv[1],"--baseline");
  const bool cost=timed || (argc==3 && !std::strcmp(argv[1],"--cost"));
  const bool smoke=argc==3 && !cost && !streamFlag;
  CHECK((cost || streamFlag) ? N==4 : (smoke || N==8));
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  const std::string root=(sweep||fence)?std::string(argv[2])+"/":"";
  FILE* out=std::fopen((sweep||fence)?(root+"events.csv").c_str():argv[(cost||streamFlag)?2:1],"wx");
  CHECK(out);
  FILE* quiet=nullptr;
  if(smoke || cost) {
    quiet=cost?out:std::fopen(argv[2],"wx");
    CHECK(quiet);
    if(timed) std::fputs("mode,op,cycles,repeat,rank,event_ms,plan_ns,abort_reads,bitmap_reads\n",quiet);
    else std::fputs("mode,op,cycles,repeat,rank,warp,start_ns,end_ns,reads\n",quiet);
  }
  constexpr const char* flagHeader="op,cycles,repeat,rank,warp,jitter,pre_lo,pre_hi,post_lo,post_hi,pre_write,work_begin,work_end,or_begin,or_end,and_begin,and_end,last,seen,resume,next,tile,resumed_tile,completed,reads,abort_reads\n";
  std::array<FILE*,5> traces{};
  const std::array<Policy,5> variants{{
    {"v0",BitmapBoundaryOnly,false,BitmapRead::Clock,false,true},
    {"v1",0,false,BitmapRead::Full,false,false,true},
    {"v2",0,false,BitmapRead::Acquire,false,false,true},
    {"v3",0,false,BitmapRead::Volatile,false,false,true},
    {"v4",0,false,BitmapRead::VolatileNoFence,false,false,true}
  }};
  if(sweep) {
    std::fputs("mode,ctas,op,cycles,repeat,rank,event_ms,checks,polls,jitter\n",out);
    traces[0]=std::fopen((root+"flag.csv").c_str(),"wx");
    CHECK(traces[0]);
    if(t50) std::fputs("shared_begin,shared_end,",traces[0]);
    std::fputs("mode,ctas,",traces[0]);
    std::fputs(flagHeader,traces[0]);
  } else if(fence) {
    std::fputs("mode,op,cycles,repeat,rank,event_ms,plan_ns,abort_reads,bitmap_reads\n",out);
    for(int v=1;v<=4;++v) {
      traces[v]=std::fopen((root+variants[v].name+"/flag.csv").c_str(),"wx");
      CHECK(traces[v]);
      std::fputs(flagHeader,traces[v]);
    }
  } else if(streamFlag) std::fputs(flagHeader,out);
  else if(!cost) std::fputs("mode,op,cycles,repeat,rank,warp,jitter,pre_lo,pre_hi,post_lo,post_hi,set_ns,set_return_ns,all_ack_ns,clear_ns,clear_return_ns,first_ns,last_ns,seen_ns,resume_ns,next_ns,end_ns,checkpoint,resumed_tile,completed,total\n",out);
  Team team{};
  Control* control;
  Ping* clock;
  initialize(team,control,clock,streamFlag,ctas);
  std::printf("BITMAP_MEASURE_START epoch=%ld gpus=%d smoke=%d\n",long(std::time(nullptr)),N,int(smoke));
  std::mt19937 gen(20261228);
  unsigned seed=0;
  struct Case {unsigned delay; Policy policy;};
  std::vector<Case> cases;
  if(!smoke && !cost && !streamFlag) for(unsigned cycles:Delays) for(auto policy:{Boundary,Exit}) cases.push_back({cycles,policy});
  std::array<unsigned,4> delays{0,2816,8192,16384};
  if(red) redSweep(team,control,clock,out,traces[0],ctas,std::stoi(argv[4]));
  else if(t50) t50Sweep(team,control,clock,out,traces[0],ctas,std::stoi(argv[4]),wide);
  else if(sweep) warpSweep(team,control,clock,out,traces[0],ctas);
  for(int rep=-1;!sweep && rep<((smoke||cost)?SmokeSamples:Samples);rep++) {
    if(streamFlag) {
      std::shuffle(delays.begin(),delays.end(),gen);
      const Policy dual{"flag",0,false,BitmapRead::Full,false,false,true};
      for(unsigned cycles:delays) {
        unsigned jitter=10000+gen()%40001;
        const bool rsFirst=(rep+1)%2;
        for(bool rs:{rsFirst,!rsFirst}) {
          ++seed;
          if(fence) {
            std::array<int,5> order{0,1,2,3,4};
            std::shuffle(order.begin(),order.end(),gen);
            for(int v:order) {
              std::printf("TRIAL repeat=%d mode=%s cycles=%u op=%s\n",rep,variants[v].name,cycles,rs?"rs":"ag");
              trial(team,control,clock,out,rep,rs,cycles,variants[v],jitter,seed,false,true);
              if(v) trial(team,control,clock,traces[v],rep,rs,cycles,variants[v],jitter,seed,false);
            }
          } else {
            std::printf("TRIAL repeat=%d mode=flag cycles=%u op=%s\n",rep,cycles,rs?"rs":"ag");
            trial(team,control,clock,out,rep,rs,cycles,dual,jitter,seed,false);
          }
        }
      }
    }
    if(smoke || cost) {
      std::shuffle(delays.begin(),delays.end(),gen);
      for(unsigned cycles:delays) {
        const unsigned jitter=10000+gen()%40001;
        std::vector<Policy> policies{Boundary,Continuous,Periodic};
        if(timed) policies={{"raw",BitmapBoundaryOnly,false,BitmapRead::Clock,false,true},
                            {"clock",BitmapBoundaryOnly,false,BitmapRead::Clock},
                            {"clock64gap",BitmapBoundaryOnly,false,BitmapRead::Clock,true},
                            {"full",BitmapBoundaryOnly,false,BitmapRead::Full},
                            {"full64gap",BitmapBoundaryOnly,false,BitmapRead::Full,true}};
        else if(cost) policies={{"clock",BitmapBoundaryOnly,false,BitmapRead::Clock},
                           {"local",BitmapBoundaryOnly,false,BitmapRead::Local},
                           {"acquire",BitmapBoundaryOnly,false,BitmapRead::Acquire},
                           {"full",BitmapBoundaryOnly,false,BitmapRead::Full}};
        std::shuffle(policies.begin(),policies.end(),gen);
        const bool rsFirst=(rep+1)%2;
        for(bool rs:{rsFirst,!rsFirst}) {
          ++seed;
          for(auto policy:policies) {
            std::printf("TRIAL repeat=%d mode=%s cycles=%u op=%s\n",rep,policy.name,cycles,rs?"rs":"ag");
            trial(team,control,clock,quiet,rep,rs,cycles,policy,jitter,seed,false,timed);
            if(!cost) trial(team,control,clock,out,rep,rs,cycles,policy,jitter,seed,true);
          }
        }
      }
    }
    std::shuffle(cases.begin(),cases.end(),gen);
    for(const auto& item:cases) {
      unsigned jitter=10000+gen()%40001;
      const bool rsFirst=(rep+1)%2;
      for(bool rs:{rsFirst,!rsFirst}) {
        std::printf("TRIAL repeat=%d mode=%s cycles=%u op=%s\n",rep,item.policy.name,item.delay,rs?"rs":"ag");
        trial(team,control,clock,out,rep,rs,item.delay,item.policy,jitter,++seed,true);
      }
    }
    std::printf("VERIFIED repeat=%d\n",rep);
  }
  CHECK(!std::fclose(out));
  for(auto file:traces) if(file) CHECK(!std::fclose(file));
  if(smoke) CHECK(!std::fclose(quiet));
  NCCL(ncclGroupStart());
  for(int i=0;i<N;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    for(auto& pair:r.graphs) for(auto g:pair) if(g) CUDA(cudaGraphExecDestroy(g));
    NCCL(ncclDevCommDestroy(r.comm,&r.dev));
  }
  NCCL(ncclGroupEnd());
  for(int i=0;i<N;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    NCCL(ncclCommWindowDeregister(r.comm,r.dataWindow));
    NCCL(ncclCommWindowDeregister(r.comm,r.bitmapWindow));
    NCCL(ncclMemFree(r.full));
    NCCL(ncclMemFree(r.bitmap));
    for(auto p:r.entries) CUDA(cudaFree(p));
    if(r.sweep) CUDA(cudaFree(r.sweep));
    CUDA(cudaFree(r.probe)); CUDA(cudaFree(r.table)); CUDA(cudaFree(r.errors));
    CUDA(cudaFree(r.local)); CUDA(cudaFree(r.refs));
    CUDA(cudaStreamDestroy(r.stream)); CUDA(cudaStreamDestroy(r.control));
    CUDA(cudaEventDestroy(r.event));
    CUDA(cudaEventDestroy(r.begin));
    CUDA(cudaEventDestroy(r.end));
    NCCL(ncclCommDestroy(r.comm));
  }
  CUDA(cudaSetDevice(0));
  CUDA(cudaFree(control)); CUDA(cudaFree(clock));
  std::puts("BITMAP_OUTPUTS_VERIFIED");
}
