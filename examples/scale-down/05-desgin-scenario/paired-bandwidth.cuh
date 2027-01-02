// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside experiment. Modes 0/1 are the 07 fused reference kernels,
// 2/3 include the independent controller without/with worker instrumentation.
void pairedBandwidth(int n) {
  each([](Rank& r,int i){
    auto& d=duplex[i];
    for (int k=0;k<4;++k) {
      begin(r.bg);
      auto* agMc=r.multi-i*Shard/16;
      if (k==0) syncPair<Raw,false,false><<<Ctas,512,0,r.bg>>>(r.dev,r.local,agMc,d.rsMc,d.rsOut,1,nullptr);
      if (k==1) syncPair<Loads,false,false><<<Ctas,512,0,r.bg>>>(r.dev,r.local,agMc,d.rsMc,d.rsOut,1,nullptr);
      if (k==2) launchPair<false>(r,i,extra[i].a,false);
      if (k==3) launchPair<true>(r,i,extra[i].a,false);
      d.graphs[k]=finish(r.bg,extra[i].a.state);
    }
  });
  for (int j=-1;j<n;++j) {
    for (int k=0;k<4;++k) {
      each([](Rank& r,int i){
        CUDA(cudaMemsetAsync(extra[i].a.state,0,sizeof(Shared),r.bg));
        CUDA(cudaMemsetAsync(r.c,0,sizeof(Control),r.bg));
        CUDA(cudaMemsetAsync(r.full,0,N*Shard,r.bg));
        data<<<512,256,0,r.bg>>>((__nv_bfloat16*)r.local,i,false,false,nullptr);
        rsData(r,i,false);
      });
      syncAll();
      each([&](Rank& r,int i){ CUDA(cudaGraphLaunch(duplex[i].graphs[k],r.bg)); });
      syncAll();
      each([](Rank& r,int i){
        data<<<512,256,0,r.bg>>>((__nv_bfloat16*)r.full,i,false,true,&r.c->errors);
        rsData(r,i,true);
      });
      syncAll();
      each([](Rank& r,int){
        Control log{};
        CUDA(cudaMemcpy(&log,r.c,sizeof(log),cudaMemcpyDeviceToHost));
        REQUIRE(!log.errors);
      });
    }
  }
  each([](Rank&,int i){ for (auto g:duplex[i].graphs) CUDA(cudaGraphExecDestroy(g)); });
}
