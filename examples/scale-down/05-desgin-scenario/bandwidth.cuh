// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside experiment after setup. Match the two standalone tests:
// one warmup, no foreground, pristine output and a full check on every launch.
template<bool RS> void bandwidth(int n) {
  int blocks=captureNative<RS>();
  each([&](Rank& r,int i){
    auto& e=extra[i];
    begin(r.bg);
    unified<RS,false><<<blocks,512,0,r.bg>>>(r.dev,r.local,r.multi,e.a,false);
    r.quiet=finish(r.bg,e.a.state);
    begin(r.bg);
    unified<RS,true><<<blocks,512,0,r.bg>>>(r.dev,r.local,r.multi,e.a,false);
    r.active=finish(r.bg,e.a.state);
  });
  for (int j=-1;j<n;++j) {
    for (int mode=0;mode<3;++mode) {
      each([](Rank& r,int i) {
        CUDA(cudaMemsetAsync(extra[i].a.state,0,sizeof(Shared),r.bg));
        CUDA(cudaMemsetAsync(r.c,0,sizeof(Control),r.bg));
        CUDA(cudaMemsetAsync(RS?r.local:r.full,0,RS?Shard:Shard*N,r.bg));
        data<<<512,256,0,r.bg>>>((__nv_bfloat16*)(RS?r.full:r.local),i,RS,false,nullptr);
      });
      syncAll();
      each([&](Rank& r,int) {
        CUDA(cudaGraphLaunch(mode==0?r.native:mode==1?r.quiet:r.active,r.bg));
      });
      syncAll();
      each([](Rank& r,int i) {
        data<<<512,256,0,r.bg>>>((__nv_bfloat16*)(RS?r.local:r.full),i,RS,true,&r.c->errors);
      });
      syncAll();
      each([](Rank& r,int) {
        Control log{};
        CUDA(cudaMemcpy(&log,r.c,sizeof(log),cudaMemcpyDeviceToHost));
        REQUIRE(!log.errors);
      });
    }
  }
  each([](Rank& r,int){
    CUDA(cudaGraphExecDestroy(r.native));
    CUDA(cudaGraphExecDestroy(r.quiet));
    CUDA(cudaGraphExecDestroy(r.active));
  });
}
