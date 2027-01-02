// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "unified.cuh"
#include <array>
#if USE_MBARRIER
#include "paired.cuh"
#endif

namespace experiment {
struct Extra {
  ncclWindow_t window;
  Args a;
  float *x,*y,*broadcastOut;
  Ping* ping;
  cudaGraphExec_t background[3]{}, foreground[3]{};
};
Extra extra[N];
#if USE_MBARRIER
constexpr int DataWarps=PairWorkers;
#else
constexpr int DataWarps=Workers;
#endif
constexpr size_t Bytes=BroadcastCount*sizeof(float), Window=Bytes+(2<<20);
cublasHandle_t blas;

void syncAll() {
  each([](Rank& r,int){ CUDA(cudaStreamSynchronize(r.bg)); CUDA(cudaStreamSynchronize(r.fg)); });
}
void init() {
  setup();
#if USE_MBARRIER
  allocateDuplex();
#endif
  each([](Rank& r,int i){
    auto& e=extra[i];
    e.a.log=r.c;
    NCCL(ncclMemAlloc((void**)&e.a.state,Window));
    e.y=(float*)((char*)e.a.state+(2<<20));
    CUDA(cudaMalloc(&e.x,Bytes));
    fill<<<256,256,0,r.bg>>>(e.x);
    if (!i) REQUIRE(cublasCreate(&blas)==CUBLAS_STATUS_SUCCESS);
  });
  syncAll();
  group([](Rank& r,int i){
    auto& e=extra[i];
    NCCL(ncclCommWindowRegister(r.comm,e.a.state,Window,&e.window,NCCL_WIN_COLL_SYMMETRIC));
  });
  each([](Rank& r,int i){
    auto& e=extra[i];
    NCCL(ncclGetMultimemDevicePointer(e.window,0,r.dev.lsaMultimem,(void**)&e.a.mc));
    e.broadcastOut=(float*)((char*)e.a.mc+(2<<20));
    NCCL(ncclGetLsaDevicePointer(e.window,4096,0,(void**)&e.ping));
    REQUIRE(e.a.mc && e.ping);
  });
}

using Clocks=std::array<Ping,N>;
Clocks clocks() {
  CUDA(cudaSetDevice(0));
  Clocks host{};
  CUDA(cudaMemset(extra[0].ping,0,sizeof(host)));
  CUDA(cudaStreamSynchronize(nullptr));
  for (int i=1;i<N;++i) {
    CUDA(cudaSetDevice(i));
    echo<<<1,1,0,team[i].bg>>>(extra[i].ping+i);
  }
  CUDA(cudaSetDevice(0));
  calibrate<<<N-1,1,0,team[0].bg>>>(extra[0].ping);
  syncAll();
  CUDA(cudaSetDevice(0));
  CUDA(cudaMemcpy(host.data(),extra[0].ping,sizeof(host),cudaMemcpyDeviceToHost));
  return host;
}

void workload(cudaStream_t s,Extra& e,Scenario op,Trial trial) {
  mark<<<1,1,0,s>>>(e.a.log);
#if ISOLATED
  hold<<<1,1,0,s>>>();
#else
  if (op==Local) rmsNorm<<<Side,256,0,s>>>(e.x,e.y);
  else if (op==Global) broadcast<<<128,256,0,s>>>(e.x,e.broadcastOut);
  else {
    REQUIRE(cublasSetStream(blas,s)==CUBLAS_STATUS_SUCCESS);
    float one=1,zero=0;
    REQUIRE(cublasSgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,Side,Side,Side,&one,e.x,Side,e.x,Side,
                        &zero,e.y,Side)==CUBLAS_STATUS_SUCCESS);
  }
#endif
  releaseRequest<<<1,1,0,s>>>(e.a,op,trial);
}

template<bool RS> void build(int blocks,Scenario op) {
  each([&](Rank& r,int i){
    auto& e=extra[i];
    for (Trial trial : {Solo,Concurrent,Controlled}) {
      bool yield=!i && trial==Controlled && op==Yield;
      if (trial!=Solo) {
        begin(r.bg);
#if USE_MBARRIER
        launchPair<true>(r,i,e.a,false);
#else
        unified<RS,true><<<blocks,512,0,r.bg>>>(r.dev,r.local,r.multi,e.a,false);
#endif
        if (yield) {
          workload(r.bg,e,op,trial);
#if USE_MBARRIER
        launchPair<true>(r,i,e.a,true);
#else
        unified<RS,true><<<blocks,512,0,r.bg>>>(r.dev,r.local,r.multi,e.a,true);
#endif
        }
        e.background[trial]=finish(r.bg,e.a.state);
        CUDA(cudaGraphUpload(e.background[trial],r.bg));
      }
      if (!i) {
        begin(r.fg);
        spin<<<1,1,0,r.fg>>>(e.a,blocks*DataWarps,op,trial);
        if (!yield) workload(r.fg,e,op,trial);
        e.foreground[trial]=finish(r.fg,e.a.state);
        CUDA(cudaGraphUpload(e.foreground[trial],r.fg));
      }
    }
  });
  syncAll();
}

void run(bool rs,int blocks,Scenario op,Trial trial,int sample,FILE* out) {
  bool global=trial==Controlled && op==Global;
  Clocks pre{},post{};
  if (global) pre=clocks();
  each([&](Rank& r,int i){
    CUDA(cudaMemsetAsync(extra[i].a.state,0,sizeof(Shared),r.bg));
    CUDA(cudaMemsetAsync(extra[i].y,0,Bytes,r.bg));
    CUDA(cudaMemsetAsync(r.c,0,sizeof(Control),r.bg));
    CUDA(cudaMemsetAsync(rs?r.local:r.full,0,rs?Shard:Shard*N,r.bg));
#if USE_MBARRIER
    rsData(r,i,false);
#endif
    data<<<512,256,0,r.bg>>>((__nv_bfloat16*)(rs?r.full:r.local),i,rs,false,nullptr);
  });
  syncAll();
  each([&](Rank& r,int i){
    if (trial!=Solo) CUDA(cudaGraphLaunch(extra[i].background[trial],r.bg));
    if (!i) CUDA(cudaGraphLaunch(extra[i].foreground[trial],r.fg));
  });
  syncAll();
  if (global) post=clocks();
  each([&](Rank& r,int i){
    if (trial!=Solo)
      data<<<512,256,0,r.bg>>>((__nv_bfloat16*)(rs?r.local:r.full),i,rs,true,&r.c->errors);
#if USE_MBARRIER
    if (trial!=Solo) rsData(r,i,true);
#endif
    if (!ISOLATED && (!i || op==Global)) checkForeground<<<256,256,0,r.bg>>>(extra[i].y,op,&r.c->errors);
  });
  syncAll();
  Time sent=0,beginAt=0,resume=0,endAt=0,localStop=0;
  int64_t stopLo=0,stopHi=0,first=INT64_MAX,all=0;
  each([&](Rank& r,int i){
    Control log{};
    Shared s{};
    CUDA(cudaMemcpy(&log,r.c,sizeof(log),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&s,extra[i].a.state,sizeof(s),cudaMemcpyDeviceToHost));
    REQUIRE(!log.errors && !s.requests.local && !s.requests.global && !s.mask && !s.published);
    if (!i) {
      sent=log.sent; beginAt=log.successor; resume=log.resume; endAt=s.finished;
      REQUIRE(sent && sent<=beginAt && beginAt<resume);
      if (trial!=Solo) REQUIRE(beginAt<endAt);
    }
    if (trial==Solo) return;
    int stride=blocks*DataWarps;
    auto lo=std::min(pre[i].lo,post[i].lo), hi=std::max(pre[i].hi,post[i].hi);
    for (int w=0;w<stride;++w) {
      auto p=log.warp[w];
#if USE_MBARRIER
      auto peer=log.warp[w ^ Pairs];
      const unsigned steps=stepsForCta(w / PairWorkers);
      REQUIRE(p.total==steps && p.next==peer.next && p.restart==peer.restart);
#else
      REQUIRE(p.total==w+((Tiles-w+stride-1)/stride)*stride);
#endif
      if (trial!=Controlled || (i && !global)) {
        REQUIRE(!p.stopped && !p.issued);
        continue;
      }
      REQUIRE(p.stopped && p.stopped<p.issued);
#if USE_MBARRIER
      REQUIRE(p.next>0 && p.next<steps && p.next==p.restart);
#else
      REQUIRE(p.next>w && p.next<Tiles);
      REQUIRE(p.next==p.restart && (p.next-w)%stride==0);
#endif
      if (!i) {
        if (!(sent<=p.stopped && p.stopped<resume && resume<=p.issued))
          std::fprintf(stderr,"sample=%d warp=%d sent=%llu start=%llu stopped=%llu resume=%llu issue=%llu\n",
                       sample,w,sent,beginAt,p.stopped,resume,p.issued);
        REQUIRE(sent<=p.stopped && p.stopped<resume && resume<=p.issued);
        localStop=std::max(localStop,p.stopped);
      }
      stopLo=std::max(stopLo,int64_t(p.stopped)+lo);
      stopHi=std::max(stopHi,int64_t(p.stopped)+hi);
      first=std::min(first,int64_t(p.issued)+lo);
      all=std::max(all,int64_t(p.issued)+hi);
    }
  });
  const bool active=trial==Controlled;
  if (active && op==Yield) REQUIRE(localStop<=beginAt);
  if (sample>=0) std::fprintf(out,"%d,%s,%d,%d,%d,%llu,%llu,%llu,%lld,%lld,%lld,%lld,%llu\n",
    int(op),USE_MBARRIER?"ag_rs":(rs?"rs":"ag"),sample,blocks,int(trial),resume-beginAt,beginAt-sent,active?localStop-sent:0,
    (long long)(active?stopLo-int64_t(sent):0),(long long)(active?stopHi-int64_t(sent):0),
    (long long)(active?first-int64_t(resume):0),(long long)(active?all-int64_t(resume):0),
    trial==Solo?0:endAt-sent);
}

template<bool RS> void sweep(int n,int selected,FILE* out) {
#if USE_MBARRIER
  int blocks=Ctas;
#else
  int blocks=captureNative<RS>();
#endif
  for (Scenario op : {Local,Global,Yield}) {
    if (selected && selected!=op) continue;
    build<RS>(blocks,op);
    for (int j=-1;j<n;++j) {
      if (ISOLATED) run(RS,blocks,op,Controlled,j,out);
      else for (int k=0;k<3;++k) run(RS,blocks,op,Trial((k+j+3)%3),j,out);
    }
    each([](Rank&,int i){
      for (auto g:extra[i].background) if (g) CUDA(cudaGraphExecDestroy(g));
      for (auto g:extra[i].foreground) if (g) CUDA(cudaGraphExecDestroy(g));
    });
    std::fflush(out);
    std::printf("PASS scenario=%d op=%s repeats=%d\n",int(op),USE_MBARRIER?"ag_rs":(RS?"rs":"ag"),n);
    std::fflush(stdout);
  }
  if (!USE_MBARRIER) each([](Rank& r,int){ CUDA(cudaGraphExecDestroy(r.native)); });
}
#if USE_MBARRIER
#include "paired-bandwidth.cuh"
#else
#include "bandwidth.cuh"
#endif
} // namespace experiment

int main(int argc,char** argv) {
  using namespace experiment;
  REQUIRE(argc==3);
  int n=std::atoi(argv[1]),selected=std::atoi(argv[2]);
  REQUIRE(n>0 && selected>=0 && selected<=4);
  init();
  if (selected==4) {
#if USE_MBARRIER
    pairedBandwidth(n);
#else
    bandwidth<false>(n);
    bandwidth<true>(n);
#endif
  } else {
    FILE* out=std::fopen("samples.csv","wx");
    REQUIRE(out);
    std::fputs("scenario,op,sample,ctas,trial,foreground_ns,start_ns,local_stop_ns,stop_lo_ns,stop_hi_ns,first_lo_ns,all_hi_ns,bg_cta0_ns\n",out);
    sweep<false>(n,selected,out);
    if (!USE_MBARRIER) sweep<true>(n,selected,out);
    REQUIRE(!std::fclose(out));
  }
  CUDA(cudaSetDevice(0));
  REQUIRE(cublasDestroy(blas)==CUBLAS_STATUS_SUCCESS);
  each([](Rank& r,int i){
    NCCL(ncclCommWindowDeregister(r.comm,extra[i].window));
    NCCL(ncclMemFree(extra[i].a.state));
    CUDA(cudaFree(extra[i].x));
  });
#if USE_MBARRIER
  freeDuplex();
#endif
  cleanup();
}
