// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Single-process, peer-clock calibrated test of the actual persistent Plan.
#include <cuda_runtime.h>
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
  uint32_t ack[N*W],error,jitter;
  uint64_t set[2],allSeen,clear[2];
};
struct Rank {
  ncclComm_t comm;
  ncclDevComm_t dev{};
  ncclWindow_t dataWindow,bitmapWindow;
  T *full,*local;
  uint64_t* bitmap;
  unsigned *refs,*errors;
  BitmapProbe* probe;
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
__global__ void waitWorkers(Control* c,unsigned expected) {
  const auto base=now();
  for(;;) {
    bool ok=true;
    for(int i=0;i<N*W;i++) if(get(c->ack+i)!=expected) ok=false;
    if(ok) break;
    if(now()-base>Timeout) { c->error=expected; return; }
    __nanosleep(64);
  }
  const auto t=now();
  if(expected==2) c->allSeen=t;
  const auto hold=expected==1 ? c->jitter : 25000u;
  while(now()-t<hold) {}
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

void capture(Rank& r,int rank,bool rs,bool trigger,Control* control) {
  const size_t bytes=ncclMultimemPlanEntrySize();
  void* host;
  CUDA(cudaMallocHost(&host,bytes));
  ncclMultimemPlanTask_t task{{rs?r.full:r.local,rs?r.local:r.full,Elements,ncclBfloat16,ncclSum,
                                rs?ncclMultimemRS:ncclMultimemAG},0,0};
  cudaGraph_t graph{};
  CUDA(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal));
  NCCL(ncclMultimemPlanRecordFirst(r.comm,&r.dev,1,0,&task,1,host,r.entries[rs],bytes,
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
  cudaKernelNodeAttrValue attr{};
  attr.accessPolicyWindow={r.bitmap,128,1.0f,cudaAccessPropertyPersisting,cudaAccessPropertyNormal};
  CUDA(cudaGraphKernelNodeSetAttribute(kernel,cudaKernelNodeAttributeAccessPolicyWindow,&attr));
  cudaKernelNodeAttrValue readback{};
  CUDA(cudaGraphKernelNodeGetAttribute(kernel,cudaKernelNodeAttributeAccessPolicyWindow,&readback));
  auto a=readback.accessPolicyWindow;
  CHECK(a.base_ptr==r.bitmap && a.num_bytes==128 && a.hitRatio==1.0f && a.hitProp==cudaAccessPropertyPersisting);
  CUDA(cudaGraphInstantiate(&r.graphs[rs][trigger],graph,0));
  CUDA(cudaGraphDestroy(graph));
  CUDA(cudaMemcpy(r.entries[rs],host,bytes,cudaMemcpyHostToDevice));
  CUDA(cudaFreeHost(host));
  NCCL(ncclMultimemPlanSetControls(r.entries[rs],bytes,r.table,1,r.stream));
}

void initialize(Team& team,Control*& control,Ping*& clock) {
  int devices=0;
  CUDA(cudaGetDeviceCount(&devices));
  CHECK(devices==N && ncclMultimemProbeVersion()==4);
  for(int i=0;i<N;++i) {
    CUDA(cudaSetDevice(i));
    cudaDeviceProp props{};
    CUDA(cudaGetDeviceProperties(&props,i));
    CHECK(std::strstr(props.name,"H800") && props.persistingL2CacheMaxSize>0 && props.accessPolicyMaxWindowSize>=128);
    const size_t request=std::min<size_t>(props.persistingL2CacheMaxSize,1u<<20);
    CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,request));
    size_t actual;
    CUDA(cudaDeviceGetLimit(&actual,cudaLimitPersistingL2CacheSize));
    CHECK(actual>=128);
    std::printf("rank=%d device=%s l2_set_aside=%zu access_window=128 hit_ratio=1\n",i,props.name,actual);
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
    CUDA(cudaMalloc(&r.table,sizeof(SearchControl)));
    CUDA(cudaMemsetAsync(r.refs,0,sizeof(unsigned),r.stream));
    NCCL(ncclMemAlloc((void**)&r.full,N*Bytes));
    NCCL(ncclMemAlloc((void**)&r.bitmap,4096));
    CHECK(!(uintptr_t(r.bitmap)%128));
    CUDA(cudaMemsetAsync(r.bitmap,0,4096,r.stream));
    SearchControl row{};
    row.replica=r.bitmap;
    row.fastCycles=BitmapProbeMode;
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
  req.lsaBarrierCount=1;
  NCCL(ncclGroupStart());
  for(int i=0;i<N;i++) {
    CUDA(cudaSetDevice(i));
    NCCL(ncclDevCommCreate(team[i].comm,&req,&team[i].dev));
  }
  NCCL(ncclGroupEnd());
  for(int i=0;i<N;i++) {
    CUDA(cudaSetDevice(i));
    for(bool rs:{false,true}) for(bool trigger:{false,true}) capture(team[i],i,rs,trigger,control);
  }
}

void replay(Team& team, bool rs, bool trigger, bool timed=false) {
  for(int i=N-1;i>=0;--i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    if(timed) CUDA(cudaEventRecord(r.begin,r.stream));
    CUDA(cudaGraphLaunch(r.graphs[rs][trigger],r.stream));
    if(timed) CUDA(cudaEventRecord(r.end,r.stream));
  }
  sync(team);
}

void trial(Team& team,Control* device,Ping* clock,FILE* out,int repeat,bool rs,unsigned cycles,
           Policy policy,unsigned jitter,unsigned seed,bool trigger,bool timed=false) {
  const bool suspend=policy.suspend;
  CHECK(trigger || !suspend);
  CHECK(!trigger || policy.readMode==BitmapRead::Full);
  CHECK(!timed || (!trigger && !suspend && policy.gap==BitmapBoundaryOnly));
  CHECK(timed || (!policy.sparseAbort && !policy.raw));
  Control c{};
  c.jitter=jitter;
  CUDA(cudaSetDevice(0));
  CUDA(cudaMemcpy(device,&c,sizeof(c),cudaMemcpyHostToDevice));
  std::array<BitmapProbe,N> history{};
  for(int i=0;i<N;++i) {
    auto& r=team[i];
    CUDA(cudaSetDevice(i));
    auto& probe=history[i];
    probe.suspend=suspend;
    probe.pollGap=policy.gap;
    probe.readMode=policy.readMode;
    probe.sparseAbort=policy.sparseAbort;
    if(timed) {
      // The captured kernel reads the Plan descriptor on every replay.
      NCCL(ncclMultimemPlanSetControls(r.entries[rs],ncclMultimemPlanEntrySize(),
                                       policy.raw?nullptr:r.table,1,r.stream));
      CUDA(cudaMemsetAsync(r.table,0,2*sizeof(uint64_t),r.stream));
    }
    probe.acknowledgements=device->ack+i*W;
    CUDA(cudaMemcpy(r.probe,&probe,sizeof(probe),cudaMemcpyHostToDevice));
    CUDA(cudaMemsetAsync(r.errors,0,sizeof(unsigned),r.stream));
    NCCL(ncclMultimemPlanSetPauses(r.entries[rs],ncclMultimemPlanEntrySize(),&cycles,1,r.stream));
    CUDA(cudaMemsetAsync(rs?r.local:r.full,0xff,rs?Bytes:N*Bytes,r.stream));
    data<false><<<2048,256,0,r.stream>>>(r.full,r.local,i,rs,seed,r.errors);
    CUDA(cudaGetLastError());
  }
  sync(team);
  auto pre=clocks(team,clock);
  replay(team,rs,trigger,timed);
  auto post=clocks(team,clock);
  CUDA(cudaSetDevice(0));
  CUDA(cudaMemcpy(&c,device,sizeof(c),cudaMemcpyDeviceToHost));
  if(c.error) std::fprintf(stderr,"Worker handshake timeout phase=%u op=%s cycles=%u repeat=%d\n",c.error,rs?"rs":"ag",cycles,repeat);
  if(trigger) {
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
} // namespace

int main(int argc,char** argv) {
  CHECK(argc==2 || argc==3);
  const bool timed=argc==3 && !std::strcmp(argv[1],"--baseline");
  const bool cost=timed || (argc==3 && !std::strcmp(argv[1],"--cost"));
  const bool smoke=argc==3 && !cost;
  CHECK(cost ? N==4 : (smoke || N==8));
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  FILE* out=std::fopen(argv[cost?2:1],"wx");
  CHECK(out);
  FILE* quiet=nullptr;
  if(smoke || cost) {
    quiet=cost?out:std::fopen(argv[2],"wx");
    CHECK(quiet);
    if(timed) std::fputs("mode,op,cycles,repeat,rank,event_ms,plan_ns,abort_reads,bitmap_reads\n",quiet);
    else std::fputs("mode,op,cycles,repeat,rank,warp,start_ns,end_ns,reads\n",quiet);
  }
  if(!cost) std::fputs("mode,op,cycles,repeat,rank,warp,jitter,pre_lo,pre_hi,post_lo,post_hi,set_ns,set_return_ns,all_ack_ns,clear_ns,clear_return_ns,first_ns,last_ns,seen_ns,resume_ns,next_ns,end_ns,checkpoint,resumed_tile,completed,total\n",out);
  Team team{};
  Control* control;
  Ping* clock;
  initialize(team,control,clock);
  std::printf("BITMAP_MEASURE_START epoch=%ld gpus=%d smoke=%d\n",long(std::time(nullptr)),N,int(smoke));
  std::mt19937 gen(20261228);
  unsigned seed=0;
  struct Case {unsigned delay; Policy policy;};
  std::vector<Case> cases;
  if(!smoke && !cost) for(unsigned cycles:Delays) for(auto policy:{Boundary,Exit}) cases.push_back({cycles,policy});
  std::array<unsigned,4> delays{0,2816,8192,16384};
  for(int rep=-1;rep<((smoke||cost)?SmokeSamples:Samples);rep++) {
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
  if(smoke) CHECK(!std::fclose(quiet));
  NCCL(ncclGroupStart());
  for(int i=0;i<N;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    for(auto& pair:r.graphs) for(auto g:pair) CUDA(cudaGraphExecDestroy(g));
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
