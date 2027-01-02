// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include "worker.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(2); } } while (0)
#define CUDA(x) do { auto e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); std::exit(3); } } while (0)
#define NCCL(x) do { auto e = (x); if (e != ncclSuccess) { std::fprintf(stderr, "%s: %s\n", #x, ncclGetErrorString(e)); std::exit(4); } } while (0)

namespace experiment {
struct Rank {
  ncclComm_t comm;
  ncclDevComm_t dev{};
  ncclWindow_t window;
  uint4 *full, *local, *multi;
  Control* c;
  cudaStream_t bg, fg;
  cudaGraphExec_t native, quiet, active, signal;
};
Rank team[N];

template<class F> void each(F fn) {
  for (int i=0; i<N; ++i) {
    CUDA(cudaSetDevice(i));
    fn(team[i], i);
  }
}
template<class F> void group(F fn) {
  NCCL(ncclGroupStart());
  each(fn);
  NCCL(ncclGroupEnd());
}

void setup() {
  ncclComm_t comms[N];
  NCCL(ncclCommInitAll(comms, N, nullptr));
  each([&](Rank& r, int i) {
    r.comm = comms[i];
    CUDA(cudaStreamCreateWithFlags(&r.bg, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&r.fg, cudaStreamNonBlocking));
    CUDA(cudaMalloc(&r.local, Shard));
    CUDA(cudaMalloc(&r.c, sizeof(Control)));
    CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 65536));
    NCCL(ncclMemAlloc((void**)&r.full, Shard*N));
  });
  group([](Rank& r, int) {
    NCCL(ncclCommWindowRegister(r.comm, r.full, Shard*N, &r.window, NCCL_WIN_COLL_SYMMETRIC));
  });
  ncclDevCommRequirements req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.lsaMultimem = true;
  req.lsaBarrierCount = MaxBlocks;
  group([&](Rank& r, int) { NCCL(ncclDevCommCreate(r.comm, &req, &r.dev)); });
  each([](Rank& r, int i) {
    REQUIRE(r.dev.lsaSize==N && r.dev.rank==i);
    NCCL(ncclGetMultimemDevicePointer(r.window, i*Shard, r.dev.lsaMultimem, (void**)&r.multi));
    REQUIRE(r.multi);
  });
}

void begin(cudaStream_t s) { CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); }
cudaGraphExec_t finish(cudaStream_t s, Control* ctrl, int* blocks=nullptr, cudaGraph_t captured=nullptr) {
  cudaGraph_t graph=captured;
  if (!captured) CUDA(cudaStreamEndCapture(s, &graph));
  size_t count=0;
  CUDA(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CUDA(cudaGraphGetNodes(graph, nodes.data(), &count));
  int kernels=0;
  for (auto node : nodes) {
    cudaGraphNodeType type;
    CUDA(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    ++kernels;
    if (blocks) {
      CUDA_KERNEL_NODE_PARAMS p{};
      REQUIRE(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &p)==CUDA_SUCCESS);
      REQUIRE(p.blockDimX==512 && p.gridDimX>0 && p.gridDimX<=MaxBlocks);
      REQUIRE(!*blocks || *blocks==int(p.gridDimX));
      *blocks=p.gridDimX;
    } else {
      cudaKernelNodeAttrValue attr{};
      attr.accessPolicyWindow={ctrl,128,1.f,cudaAccessPropertyPersisting,cudaAccessPropertyNormal};
      CUDA(cudaGraphKernelNodeSetAttribute(node,cudaKernelNodeAttributeAccessPolicyWindow,&attr));
    }
  }
  REQUIRE(kernels && (!blocks || kernels==1));
  cudaGraphExec_t exec;
  CUDA(cudaGraphInstantiate(&exec,graph,0));
  CUDA(cudaGraphDestroy(graph));
  return exec;
}

template<bool RS> int build() {
  int blocks=0;
  each([](Rank& r,int){ begin(r.bg); });
  group([](Rank& r,int){
    if constexpr (RS) NCCL(ncclReduceScatter(r.full,r.local,Shard/2,ncclBfloat16,ncclSum,r.comm,r.bg));
    else NCCL(ncclAllGather(r.local,r.full,Shard/2,ncclBfloat16,r.comm,r.bg));
  });
  cudaGraph_t graphs[N];
  each([&](Rank& r,int i){ CUDA(cudaStreamEndCapture(r.bg, &graphs[i])); });
  each([&](Rank& r,int i){ r.native=finish(r.bg,nullptr,&blocks,graphs[i]); });
  std::printf("%s blocks=%d threads=512\n", RS?"rs":"ag", blocks);
  each([&](Rank& r,int i) {
    begin(r.bg);
    warpCollective<RS,false><<<blocks,512,0,r.bg>>>(r.dev,r.local,r.multi,r.c,false);
    r.quiet=finish(r.bg,r.c);
    begin(r.bg);
    warpCollective<RS,true><<<blocks,512,0,r.bg>>>(r.dev,r.local,r.multi,r.c,false);
    if (Checkpoint && !i) {
      holdAndResume<<<1,1,0,r.bg>>>(r.c);
      warpCollective<RS,true><<<blocks,512,0,r.bg>>>(r.dev,r.local,r.multi,r.c,true);
    }
    r.active=finish(r.bg,r.c);
    if (!i) {
      begin(r.fg);
      signalStart<<<1,1,0,r.fg>>>(r.c,blocks*Workers);
      if (!Checkpoint) holdAndResume<<<1,1,0,r.fg>>>(r.c);
      r.signal=finish(r.fg,r.c);
    }
    CUDA(cudaGetLastError());
  });
  return blocks;
}

__global__ void data(__nv_bfloat16* buf, int rank, bool rs, bool verify, unsigned* errors) {
  size_t shard=Shard/2;
  for (size_t j=blockIdx.x*blockDim.x+threadIdx.x; j<shard*(rs!=verify?N:1); j+=gridDim.x*blockDim.x) {
    if (!verify) buf[j]=__float2bfloat16(float(rank+1+j%13));
    else {
      int expected=rs ? N*(N+1)/2+N*((rank*shard+j)%13) : 1+j/shard+(j%shard)%13;
      if (__bfloat162float(buf[j])!=expected) atomicAdd(errors,1u);
    }
  }
}

void run(bool rs,int blocks,int mode,int sample,FILE* out) {
  each([&](Rank& r,int i){
    CUDA(cudaMemsetAsync(r.c,0,sizeof(Control),r.bg));
    CUDA(cudaMemsetAsync(rs?r.local:r.full,0,rs?Shard:N*Shard,r.bg));
    data<<<512,256,0,r.bg>>>((__nv_bfloat16*)(rs?r.full:r.local),i,rs,false,nullptr);
  });
  each([](Rank& r,int){ CUDA(cudaStreamSynchronize(r.bg)); });
  each([&](Rank& r,int i){
    CUDA(cudaGraphLaunch(mode==0?r.native:mode==1?r.quiet:r.active,r.bg));
    if (!i && mode==2) CUDA(cudaGraphLaunch(r.signal,r.fg));
  });
  each([](Rank& r,int){ CUDA(cudaStreamSynchronize(r.bg)); CUDA(cudaStreamSynchronize(r.fg)); });
  each([&](Rank& r,int i){
    data<<<512,256,0,r.bg>>>((__nv_bfloat16*)(rs?r.local:r.full),i,rs,true,&r.c->errors);
  });
  each([&](Rank& r,int i){
    Control log{};
    CUDA(cudaStreamSynchronize(r.bg));
    CUDA(cudaMemcpy(&log,r.c,sizeof(log),cudaMemcpyDeviceToHost));
    REQUIRE(!log.errors && !log.request);
    if (mode!=2) return;
    Time last=0, first=~0ull, all=0;
    const int stride=blocks*Workers;
    for (int w=0; w<stride; w++) {
      auto p=log.warp[w];
      REQUIRE(p.total==w+((Tiles-w+stride-1)/stride)*stride);
      if (i) { REQUIRE(!p.stopped && !p.issued); continue; }
      REQUIRE(log.sent && log.sent<=p.stopped && p.stopped<log.resume && log.resume<=p.issued);
      REQUIRE(p.next>w && p.next<Tiles && p.next==p.restart && (p.next-w)%stride==0);
      last=std::max(last,p.stopped);
      first=std::min(first,p.issued);
      all=std::max(all,p.issued);
    }
    if (i) return;
    REQUIRE(!Checkpoint || (last<=log.successor && log.successor<log.resume));
    if (sample>=0) std::fprintf(out,"%s,%d,%d,%llu,%llu,%llu,%llu\n",rs?"rs":"ag",sample,blocks,
       last-log.sent,Checkpoint?log.successor-log.sent:0,first-log.resume,all-log.resume);
  });
}

template<bool RS> void experimentOp(int n,bool timing,FILE* out) {
  int blocks=build<RS>();
  for (int j=-1;j<n;++j) {
    if (timing) run(RS,blocks,2,j,out);
    else { run(RS,blocks,0,j,out); run(RS,blocks,1,j,out); }
  }
  each([](Rank& r,int i) {
    CUDA(cudaGraphExecDestroy(r.native));
    CUDA(cudaGraphExecDestroy(r.quiet));
    CUDA(cudaGraphExecDestroy(r.active));
    if (!i) CUDA(cudaGraphExecDestroy(r.signal));
  });
}
}  // namespace experiment

int main(int argc,char** argv) {
  using namespace experiment;
  REQUIRE(argc==3);
  int n=std::atoi(argv[1]);
  REQUIRE(n>0);
  bool timing=std::atoi(argv[2])!=0;
  FILE* out=timing?std::fopen("timing.csv","wx"):stdout;
  REQUIRE(out);
  if (timing) std::fputs("op,sample,blocks,stop_ns,exit_ns,first_issue_ns,all_issue_ns\n",out);
  setup();
  experimentOp<false>(n,timing,out);
  experimentOp<true>(n,timing,out);
  if (timing) REQUIRE(!std::fclose(out));
  each([](Rank& r,int){
    NCCL(ncclDevCommDestroy(r.comm,&r.dev));
    NCCL(ncclCommWindowDeregister(r.comm,r.window));
    NCCL(ncclMemFree(r.full));
    CUDA(cudaFree(r.local));
    CUDA(cudaFree(r.c));
    CUDA(cudaStreamDestroy(r.bg));
    CUDA(cudaStreamDestroy(r.fg));
  });
  each([](Rank& r,int){ NCCL(ncclCommDestroy(r.comm)); });
}
