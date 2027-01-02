// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "team.cuh"

namespace experiment {
template<bool RS> int build() {
  int blocks=captureNative<RS>();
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
  cleanup();
}
