// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// V5 AllGather / ReduceScatter probe derived from h800-bitmap/latency.cu.
// Only the control path changes between measurements.
#include <cuda.h>
#include <dlfcn.h>
#include "edge.cuh"
extern "C" __global__ void pausePlaceholder(uint64_t*,uint64_t*);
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
#include <chrono>
#include <thread>
#include <string>

extern "C" int ncclMultimemProbeVersion();
extern "C" int ncclBitmapModelCtas(ncclComm_t, int, size_t);
extern "C" void ncclBitmapBlockWarps(int);
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x); std::exit(2); } } while (0)
#define CUDA(x) do { auto err_=(x); if(err_!=cudaSuccess) { std::fprintf(stderr,"CUDA %d %s: %s\n",__LINE__,#x,cudaGetErrorString(err_)); std::exit(3); } } while(0)
#define NCCL(x) do { auto err_=(x); if(err_!=ncclSuccess) { std::fprintf(stderr,"NCCL %d %s: %s\n",__LINE__,#x,ncclGetErrorString(err_)); std::exit(4); } } while(0)

namespace {
constexpr int N=BITMAP_GPUS, Local=BITMAP_LOCAL_GPUS, W=16, Pings=32;
static_assert(N>=2 && N<=64 && Local>=1 && N%Local==0);
constexpr size_t Bytes=128ull<<20, Elements=Bytes/2;
constexpr uint64_t Timeout=1000000000ull;
struct Layout {
  int rs, ctas, warps;
  int workers() const { return ctas*(warps-1); }
  const char* op() const { return rs ? "rs" : "ag"; }
};
int modelCtas[2]{};
using T=__nv_bfloat16;
struct alignas(128) Ping {
  uint32_t seq, ack;
  uint64_t peer;
  int64_t lo,hi;
};
struct Control {
  uint32_t ack[N*15*BitmapMaxCtas],error,jitter;
  uint64_t set[2],allSeen,clear[2],successor;
  FlagEdge on,off;
};
struct Rank {
  ncclComm_t comm;
  ncclDevComm_t dev{};
  ncclWindow_t dataWindow,bitmapWindow;
  T *full,*local;
  uint64_t *bitmap,*multicast;
  uint32_t* flag;
  unsigned* errors;
  BitmapProbe* probe;
  BitmapSweep* sweep;
  SearchControl* table;
  cudaStream_t stream,control;
  cudaEvent_t event, begin, end;
  void* entry;
  cudaGraphExec_t graph;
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
enum class SetPath : unsigned { Stream, Source, Independent, Foreground, Adjacent };

__global__ void waitWorkers(Control* c,unsigned expected,bool stamp=false,int workers=W,
                            unsigned* flag=nullptr,SetPath path=SetPath::Stream) {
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
  if(stamp) {
    // Only this aligned word is communicated. Defer trace stores until after publication.
    c->set[0]=now();
    if(path==SetPath::Source) markFlag(flag,1,&c->on);
  }
}

// Common successor of the foreground operation. B clears in source, E at
// its first SASS instruction. All paths execute the same successor.
extern "C" __global__ void afterForeground(Control* c,unsigned* flag,bool source) {
  if(source) markFlag(flag,0,&c->off);
  c->successor=now();
}

__global__ void independentFlag(unsigned* flag,unsigned value,FlagEdge* edge) {
  markFlag(flag,value,edge);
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


// A rank-specific pattern also distinguishes peers more than 17 ranks apart.
__device__ int value(int peer, size_t idx, unsigned seed) {
  return 1+((idx*13 + (idx>>11)*7 + peer*5 + seed)%(N<=16 ? 17 : 127));
}
// Each BF16 RS operand is in [1,4]. All partial sums are exact up to
// 64 ranks. The full-buffer index includes the destination shard.
__device__ int rsValue(int peer, size_t i, unsigned seed) {
  unsigned x=unsigned(i)^seed^(unsigned(peer+1)*0x9e3779b9u);
  x ^= x>>16;
  x *= 0x7feb352du;
  return 1+((x^(x>>15)) & 3);
}
template<bool Verify>
__global__ void data(T* full,T* local,int rank,bool rs,unsigned seed,unsigned* error) {
  const size_t n=Elements*((rs!=Verify)?N:1);
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
    if constexpr (!Verify) {
      (rs?full:local)[i]=__float2bfloat16(float(rs?rsValue(rank,i,seed):value(rank,i,seed)));
    } else {
      int want=0;
      if(rs) {
        for(int peer=0;peer<N;peer++) want+=rsValue(peer,rank*Elements+i,seed);
      } else want=value(i/Elements,i%Elements,seed);
      if(__bfloat162float((rs?local:full)[i])!=float(want)) atomicAdd(error,1u);
    }
  }
}

#include "team.cuh"

void capture(Rank& r, Layout layout) {
  const int ctas=layout.ctas;
  if(r.graph) CUDA(cudaGraphExecDestroy(r.graph));
  ncclBitmapBlockWarps(layout.warps);
  constexpr size_t window=256;
  const size_t bytes=ncclMultimemPlanEntrySize();
  void* host;
  CUDA(cudaMallocHost(&host,bytes));
  ncclMultimemPlanTask_t task{{layout.rs?r.full:r.local,layout.rs?r.local:r.full,
                                Elements,ncclBfloat16,ncclSum,layout.rs?ncclMultimemRS:ncclMultimemAG},0,0};
  cudaGraph_t graph{};
  CUDA(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal));
  NCCL(ncclMultimemPlanRecordFirst(r.comm,&r.dev,ctas,0,&task,1,host,r.entry,bytes,
                                   r.stream,0,0,r.event));
  cudaStreamCaptureStatus status;
  cudaGraph_t source{};
  unsigned long long captureId=0;
  const cudaGraphNode_t* deps=nullptr;
  size_t count=0;
  CUDA(cudaStreamGetCaptureInfo(r.stream,&status,&captureId,&source,&deps,nullptr,&count));
  CHECK(status==cudaStreamCaptureStatusActive && count==1);
  auto kernel=*deps;
  CUDA(cudaStreamEndCapture(r.stream,&graph));
  CHECK(graph==source);
  cudaGraphNodeType type;
  CUDA(cudaGraphNodeGetType(kernel,&type));
  CHECK(type==cudaGraphNodeTypeKernel);
  CUDA_KERNEL_NODE_PARAMS params{};
  CHECK(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(kernel),&params)==CUDA_SUCCESS);
  CHECK(params.gridDimX==ctas && params.blockDimX==layout.warps*32 &&
        params.gridDimY==1 && params.gridDimZ==1 && params.blockDimY==1 && params.blockDimZ==1);
  cudaKernelNodeAttrValue cluster{};
  CUDA(cudaGraphKernelNodeGetAttribute(kernel,cudaKernelNodeAttributeClusterDimension,&cluster));
  CHECK(cluster.clusterDim.x==ctas);
  std::printf("LAYOUT rank=%d op=%s ctas=%u warps=%u\n",r.dev.rank,layout.op(),params.gridDimX,params.blockDimX/32);
  cudaKernelNodeAttrValue attr{};
  attr.accessPolicyWindow={r.bitmap,window,1.0f,cudaAccessPropertyPersisting,cudaAccessPropertyNormal};
  CUDA(cudaGraphKernelNodeSetAttribute(kernel,cudaKernelNodeAttributeAccessPolicyWindow,&attr));
  cudaKernelNodeAttrValue readback{};
  CUDA(cudaGraphKernelNodeGetAttribute(kernel,cudaKernelNodeAttributeAccessPolicyWindow,&readback));
  auto a=readback.accessPolicyWindow;
  CHECK(a.base_ptr==r.bitmap && a.num_bytes==window && a.hitRatio==1.0f && a.hitProp==cudaAccessPropertyPersisting);
  CUDA(cudaGraphInstantiate(&r.graph,graph,0));
  CUDA(cudaGraphDestroy(graph));
  CUDA(cudaMemcpy(r.entry,host,bytes,cudaMemcpyHostToDevice));
  CUDA(cudaFreeHost(host));
  NCCL(ncclMultimemPlanSetControls(r.entry,bytes,r.table,1,r.stream));
}

void initialize(Team& team,Control*& control,Ping*& clock) {
  constexpr size_t window=256;
  int devices=0;
  CUDA(cudaGetDeviceCount(&devices));
  CHECK(devices==Local && ncclMultimemProbeVersion()==10);
  ncclComm_t comms[Local];
  join(comms);
  for(int i=0;i<Local;++i) {
    CUDA(cudaSetDevice(i));
    cudaDeviceProp props{};
    CUDA(cudaGetDeviceProperties(&props,i));
    {
      std::printf("DEVICE_UUID %d ",firstRank+i);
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
    std::printf("rank=%d device=%s l2_set_aside=%zu access_window=%zu hit_ratio=1\n",firstRank+i,props.name,actual,window);
    if(Local==N && i) {
      auto status=cudaDeviceEnablePeerAccess(0,0);
      if(status==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(); else CUDA(status);
    }
  }
  CUDA(cudaSetDevice(0));
  if constexpr (Local==N) {
    CUDA(cudaMalloc(&control,sizeof(Control)));
    CUDA(cudaMalloc(&clock,N*sizeof(Ping)));
  }
  for(int i=0;i<Local;i++) {
    CUDA(cudaSetDevice(i));
    Rank& r=team[i];
    r.comm=comms[i];
    CUDA(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&r.control,cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&r.event,cudaEventDisableTiming));
    CUDA(cudaEventCreate(&r.begin));
    CUDA(cudaEventCreate(&r.end));
    CUDA(cudaMalloc(&r.local,Bytes));
    CUDA(cudaMalloc(&r.errors,sizeof(unsigned)));
    CUDA(cudaMalloc(&r.probe,sizeof(BitmapProbe)));
    CUDA(cudaMalloc(&r.sweep,sizeof(BitmapSweep)));
    CUDA(cudaMalloc(&r.table,sizeof(SearchControl)));
    NCCL(ncclMemAlloc((void**)&r.full,N*Bytes));
    NCCL(ncclMemAlloc((void**)&r.bitmap,WindowBytes));
    CHECK(!(uintptr_t(r.bitmap)%128));
    CUDA(cudaMemsetAsync(r.bitmap,0,WindowBytes,r.stream));
    SearchControl row{};
    row.replica=r.bitmap;
    r.flag=reinterpret_cast<uint32_t*>(r.bitmap+16);
    row.marker=r.flag;
    row.fastCycles=BitmapWarpMode;
    row.regions=reinterpret_cast<const SearchRegion*>(r.probe);
    row.shardBytes=Bytes;
    CUDA(cudaMemcpy(r.table,&row,sizeof(row),cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&r.entry,ncclMultimemPlanEntrySize()));
  }
  sync(team);
  NCCL(ncclGroupStart());
  for(int i=0;i<Local;i++) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    NCCL(ncclCommWindowRegister(r.comm,r.full,N*Bytes,&r.dataWindow,NCCL_WIN_COLL_SYMMETRIC));
    NCCL(ncclCommWindowRegister(r.comm,r.bitmap,WindowBytes,&r.bitmapWindow,NCCL_WIN_COLL_SYMMETRIC));
  }
  NCCL(ncclGroupEnd());
  ncclDevCommRequirements req= NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.lsaMultimem=true;
  for(int rs=0;rs<2;rs++) {
    for(int i=0;i<Local;i++) {
      CUDA(cudaSetDevice(i));
      int count=ncclBitmapModelCtas(team[i].comm,rs,Bytes);
      CHECK(count>0 && count<=BitmapMaxCtas && (!i || count==modelCtas[rs]));
      modelCtas[rs]=count;
    }
  }
  req.lsaBarrierCount=std::max(modelCtas[0],modelCtas[1]);
  NCCL(ncclGroupStart());
  for(int i=0;i<Local;i++) {
    CUDA(cudaSetDevice(i));
    NCCL(ncclDevCommCreate(team[i].comm,&req,&team[i].dev));
  }
  NCCL(ncclGroupEnd());
  for(int i=0;i<Local;i++) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];

    mapPeer(r,i,control,clock);
    NCCL(ncclGetMultimemDevicePointer(r.bitmapWindow,0,r.dev.lsaMultimem,(void**)&r.multicast));
    CHECK(r.multicast);
  }
}

void requestPause(Rank& r,Control* c,int workers,SetPath path) {
  CHECK(c && r.flag && !(uintptr_t(r.flag)%4));
  waitWorkers<<<1,32,0,r.control>>>(c,1,true,workers,r.flag,path);
  CUDA(cudaGetLastError());
  if(path==SetPath::Stream) writeFlag(r,1);
  if(path==SetPath::Independent) {
    independentFlag<<<1,1,0,r.control>>>(r.flag,1,&c->on);
    CUDA(cudaGetLastError());
  }
  pausePlaceholder<<<1,1,0,r.control>>>(&c->set[1],&c->clear[0]);
  CUDA(cudaGetLastError());
  if(path==SetPath::Stream) writeFlag(r,0);
  if(path==SetPath::Independent) {
    independentFlag<<<1,1,0,r.control>>>(r.flag,0,&c->off);
    CUDA(cudaGetLastError());
  }
  afterForeground<<<1,1,0,r.control>>>(c,r.flag,path==SetPath::Source);
  CUDA(cudaGetLastError());
  CUDA(cudaStreamSynchronize(r.control));
}


void trial(Team& team,Control* device,Ping* clock,FILE* out,int repeat,Layout layout,
           unsigned jitter,unsigned seed,bool timed,SetPath path) {
  const int workers=layout.workers();
  const bool rs=layout.rs;
  constexpr unsigned cycles=0;
  Control c{};
  c.jitter=jitter;
  if (!firstRank) {
    CUDA(cudaSetDevice(0));
    CUDA(cudaMemcpy(device,&c,sizeof(c),cudaMemcpyHostToDevice));
  }
  for(int i=0;i<Local;++i) {
    auto& r=team[i];
    const int rank=firstRank+i;
    CUDA(cudaSetDevice(i));
    BitmapProbe probe{};
    probe.readMode=BitmapRead::VolatileNoFence;
    probe.relaxedRed=1;
    probe.multicast=r.multicast;
    probe.bit=uint64_t(1)<<rank;
    Control* root=Local==N ? device : &transfers.root[i]->request;
    probe.acknowledgements=root->ack+rank*workers;
    probe.sweep=r.sweep;
    BitmapSweep cfg{};
    cfg.route=BitmapRoute::Controller;
    cfg.warps=layout.warps-1;
    cfg.trace=timed?0u:2u;
    cfg.tiles=Bytes/(512*BITMAP_UNROLL);
    CUDA(cudaMemcpy(r.sweep,&cfg,sizeof(cfg),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(r.probe,&probe,sizeof(probe),cudaMemcpyHostToDevice));
    CUDA(cudaMemsetAsync(r.table,0,2*sizeof(uint64_t),r.stream));
    CUDA(cudaMemsetAsync(r.errors,0,sizeof(unsigned),r.stream));
    CUDA(cudaMemsetAsync(rs?r.local:r.full,0xff,rs?Bytes:N*Bytes,r.stream));
    data<false><<<2048,256,0,r.stream>>>(r.full,r.local,rank,rs,seed,r.errors);
    CUDA(cudaGetLastError());
  }
  sync(team);
  auto pre=clocks(team,clock);
  for(int i=Local-1;i>=0;--i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    if(timed) CUDA(cudaEventRecord(r.begin,r.stream));
    CUDA(cudaGraphLaunch(r.graph,r.stream));
    if(timed) CUDA(cudaEventRecord(r.end,r.stream));
  }
  const bool publish=!timed;
  if(publish && !firstRank) requestPause(team[0],device,workers,path);
  sync(team);
  auto post=clocks(team,clock);
  for(int i=0;i<Local;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    data<true><<<2048,256,0,r.stream>>>(r.full,r.local,firstRank+i,rs,seed,r.errors);
    CUDA(cudaGetLastError());
  }
  sync(team);
  for(int i=0;i<Local;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    uint64_t mask=~0ull;
    unsigned flag=1, errors=0;
    CUDA(cudaMemcpy(&mask,r.bitmap,sizeof(mask),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&flag,r.flag,sizeof(flag),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&errors,r.errors,sizeof(errors),cudaMemcpyDeviceToHost));
    CHECK(!mask && !flag && !errors);
  }
  collect(team,timed);
  if(firstRank) return;
  CUDA(cudaSetDevice(0));
  CUDA(cudaMemcpy(&c,device,sizeof(c),cudaMemcpyDeviceToHost));
  if(c.error) std::fprintf(stderr,"Worker handshake timeout cycles=%u repeat=%d\n",cycles,repeat);
  if(publish) {
    const bool marked=path!=SetPath::Stream;
    CHECK(c.on.hits==unsigned(marked) && c.off.hits==unsigned(marked));
    if(marked) {
      CHECK(c.set[0]<=c.on.before && c.on.before<=c.on.after && c.on.after<=c.set[1]);
      CHECK(c.clear[0]<=c.off.before && c.off.before<=c.off.after && c.off.after<=c.successor);
    }
    CHECK(c.successor>=c.clear[0]);
    CHECK(!c.error && c.set[0] && c.set[0]<=c.set[1] && c.set[1]+500000<=c.clear[0]);
  } else {
    CHECK(!c.error && !c.set[0] && !c.successor && !c.allSeen && !c.clear[0] && !c.on.hits && !c.off.hits);
  }

  const auto& pub=transfers.traces[0].probe;
  for(int i=0;i<N;++i) {
    const auto& probe=transfers.traces[i].probe;
    const auto& result=transfers.traces[i].sweep;
    CHECK(probe.relaxedRed && probe.readMode==BitmapRead::VolatileNoFence);
    CHECK(probe.bit==(uint64_t(1)<<i));
    CHECK(result.route==BitmapRoute::Controller && result.warps==layout.warps-1 && result.trace==(timed?0u:2u));
    CHECK(result.tiles==Bytes/(512*BITMAP_UNROLL));
    if(timed || i) CHECK(!probe.orStart && !probe.andStart);
    unsigned polls=0,checks=0;
    for(unsigned b=0;b<BitmapMaxCtas;b++) {
      CHECK(bool(result.polls[b])==(b<layout.ctas));
      polls+=result.polls[b];
    }
    if(publish && !i) CHECK(c.set[0]<=pub.worker[0].first && pub.worker[0].first<=pub.orStart &&
                            pub.orStart<=pub.orEnd && pub.orEnd<c.clear[0] &&
                            c.clear[0]<=pub.andStart && pub.andStart<=pub.andEnd);
    for(int w=0;w<BitmapMaxCtas*15;++w) {
      const auto& x=result.worker[w];
      if(w>=workers) {
        CHECK(!x.completed && !x.parked && !x.reads);
        continue;
      }
      const unsigned tiles=1+(result.tiles-1-w)/workers;
      CHECK(x.completed==tiles && !x.abortReads);
      CHECK(x.reads>=tiles-1);
      checks+=x.reads;
      if(timed) { CHECK(!x.first && !x.parked && !x.resumed); continue; }
      CHECK(x.first);
      if(x.parked) CHECK(x.first<=x.lastIssue && x.total==tiles && x.nextTile==x.resumedTile && x.nextTile<tiles);
      CHECK(x.parked && x.nextTile && x.lastIssue<=x.parked && x.parked<x.resumed && x.resumed<=x.nextIssue);
      if(repeat>=0) std::fprintf(out,"%lu,%lu,%lu,%u,%u,",c.on.before,c.off.before,c.off.after,c.on.hits,c.off.hits);
      if(repeat>=0) std::fprintf(out,"%u,%lu,%lu,%lu,%lu,",unsigned(path),c.on.after,
        pub.worker[0].first,result.publishBegin[w%layout.ctas],result.publishEnd[w%layout.ctas]);
      if(repeat>=0) std::fprintf(out,
        "%s,%d,%d,%s,%u,%d,%d,%d,%u,%ld,%ld,%ld,%ld,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%u,%u,%u,%u\n",
        "bitmap-v2",layout.ctas,layout.warps,layout.op(),cycles,repeat,i,w,jitter,pre[i].lo,pre[i].hi,post[i].lo,post[i].hi,
        c.set[0],c.set[1],c.clear[0],pub.orStart,pub.orEnd,pub.andStart,pub.andEnd,
        x.lastIssue,x.parked,x.resumed,x.nextIssue,x.nextTile,x.resumedTile,x.completed,x.reads,x.abortReads);
    }
    if(timed) {
      const float ms=transfers.traces[i].ms;
      CHECK(ms>0);
      if(repeat>=0) std::fprintf(out,"%u,",unsigned(path));
      if(repeat>=0) std::fprintf(out,"%s,%d,%d,%s,%u,%d,%d,%.9g,%u,%u,%u\n",
        "bitmap-v2",layout.ctas,layout.warps,layout.op(),cycles,repeat,i,ms,checks,polls,jitter);
    }
  }
}
}  // namespace

#include "kernel.cuh"

int main(int argc,char** argv) {
  CHECK(argc==4 && !std::strcmp(argv[1],"--matrix"));
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  const std::string root=std::string(argv[2])+"/";
  Team team{};
  Control* control=nullptr;
  Ping* clock=nullptr;
  initialize(team,control,clock);
  FILE *out=nullptr,*flags=nullptr;
  if(!firstRank) {
    out=std::fopen((root+"events.csv").c_str(),"wx");
    flags=std::fopen((root+"flag.csv").c_str(),"wx");
    CHECK(out && flags);
    std::fputs("path,mode,ctas,warps,op,cycles,repeat,rank,event_ms,checks,polls,jitter\n",out);
    std::fputs("set_begin,clear_begin,clear_end,set_hits,clear_hits,path,post_write,observed,shared_begin,shared_end,"
               "mode,ctas,warps,op,cycles,repeat,rank,warp,jitter,pre_lo,pre_hi,post_lo,post_hi,pre_write,work_begin,work_end,"
               "or_begin,or_end,and_begin,and_end,last,seen,resume,next,tile,resumed_tile,completed,reads,abort_reads\n",flags);
  }
  std::printf("BITMAP_MEASURE_START epoch=%ld gpus=%d local=%d first=%d\n",long(std::time(nullptr)),N,Local,firstRank);
  kernelSweep(team,control,clock,out,flags,root,std::stoi(argv[3]));
  if(!firstRank) CHECK(!std::fclose(out) && !std::fclose(flags));
  NCCL(ncclGroupStart());
  for(int i=0;i<Local;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    CUDA(cudaGraphExecDestroy(r.graph));
    NCCL(ncclDevCommDestroy(r.comm,&r.dev));
  }
  NCCL(ncclGroupEnd());
  for(int i=0;i<Local;++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    NCCL(ncclCommWindowDeregister(r.comm,r.dataWindow));
    NCCL(ncclCommWindowDeregister(r.comm,r.bitmapWindow));
    NCCL(ncclMemFree(r.full));
    NCCL(ncclMemFree(r.bitmap));
    CUDA(cudaFree(r.entry));
    if constexpr (Local!=N) CUDA(cudaFree(transfers.buffer[i]));
    if(r.sweep) CUDA(cudaFree(r.sweep));
    CUDA(cudaFree(r.probe)); CUDA(cudaFree(r.table)); CUDA(cudaFree(r.errors));
    CUDA(cudaFree(r.local));
    CUDA(cudaStreamDestroy(r.stream)); CUDA(cudaStreamDestroy(r.control));
    CUDA(cudaEventDestroy(r.event));
    CUDA(cudaEventDestroy(r.begin));
    CUDA(cudaEventDestroy(r.end));
    NCCL(ncclCommDestroy(r.comm));
  }
  CUDA(cudaSetDevice(0));
  if constexpr (Local==N) { CUDA(cudaFree(control)); CUDA(cudaFree(clock)); }
  std::puts("BITMAP_OUTPUTS_VERIFIED");
}
