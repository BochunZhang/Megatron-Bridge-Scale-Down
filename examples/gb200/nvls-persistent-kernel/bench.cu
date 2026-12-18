/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void fail(const char* msg, int line) {
  std::fprintf(stderr, "persistent smoke line %d: %s\n", line, msg);
  std::exit(EXIT_FAILURE);
}
#define REQUIRE(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (0)
#define CUDA_OK(expr) do { cudaError_t err_ = (expr); if (err_) fail(cudaGetErrorString(err_), __LINE__); } while (0)
#define NCCL_OK(expr) do { ncclResult_t err_ = (expr); if (err_) fail(ncclGetErrorString(err_), __LINE__); } while (0)

using Trace = ncclMultimemTrace_t;
constexpr int MaxCtas = 8;

struct Rank {
  ncclDevComm_t dev{};
  ncclWindow_t agWindow{}, rsWindow{};
  cudaStream_t stream{}, compute{};
  cudaEvent_t launched{};
  ncclComm_t comm{};
  unsigned char *agSend{}, *agRecv{}, *rsSend{}, *rsRecv{};
  void* queue{};
  cudaUUID_t uuid{};
};

using BF = __nv_bfloat16;
__global__ void data(BF* a, BF* b, BF* ag, BF* rs, int rank, int n, int len, int check, int seed, int* bad) {
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n*len;i+=blockDim.x*gridDim.x){
    int v=(i%13+i/1031%7+seed)%17;
    if(!check){
      if(i<len) a[i]=__float2bfloat16(rank*20+v);
      b[i]=__float2bfloat16(rank+v);
      ag[i]=__float2bfloat16(-1);
      if(i<len) rs[i]=__float2bfloat16(-1);
    } else {
      int k=i%len;
      if((check&1) && __bfloat162float(ag[i])!=i/len*20+(k%13+k/1031%7+seed)%17) atomicExch(bad,1);
      if((check&2) && i/len==rank && __bfloat162float(rs[k])!=n*v+n*(n-1)/2) atomicExch(bad,1);
    }
  }
}
int main(int argc,char** argv){
  REQUIRE(argc==2 || argc==3);
  const int pairCtas = argc == 3 ? atoi(argv[2]) : 0;
  int n=atoi(argv[1]);
  REQUIRE(n==4 || n==8);
  REQUIRE(argc == 2 || pairCtas == 1 || pairCtas == 2 || (n == 4 && pairCtas == 4));
  size_t Capacity=(1ull<<30)/n;
  constexpr int rounds=35;
  int available;
  CUDA_OK(cudaGetDeviceCount(&available));
  REQUIRE(n <= available);
  std::vector<ncclComm_t> comms(n);
  std::vector<Rank> ranks(n);
  NCCL_OK(ncclCommInitAll(comms.data(), n, nullptr));
  for (int i = 0; i < n; ++i) {
    auto& r = ranks[i];
    CUDA_OK(cudaSetDevice(i));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, i));
    r.uuid = prop.uuid;
    r.comm = comms[i];
    CUDA_OK(cudaStreamCreateWithFlags(&r.compute, cudaStreamNonBlocking));
    CUDA_OK(cudaEventCreateWithFlags(&r.launched, cudaEventDisableTiming));
    CUDA_OK(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking));
    CUDA_OK(cudaMalloc(&r.agSend, Capacity));
    CUDA_OK(cudaMalloc(&r.rsRecv, Capacity));
    CUDA_OK(cudaHostAlloc(&r.queue, ncclMultimemQueueSize(2*rounds), cudaHostAllocMapped));
    NCCL_OK(ncclMemAlloc((void**)&r.agRecv, n * Capacity));
    NCCL_OK(ncclMemAlloc((void**)&r.rsSend, n * Capacity));
  }
  NCCL_OK(ncclGroupStart());
  for (int i = 0; i < n; ++i) {
    auto& r = ranks[i];
    CUDA_OK(cudaSetDevice(i));
    NCCL_OK(ncclCommWindowRegister(comms[i], r.agRecv, n * Capacity, &r.agWindow, NCCL_WIN_COLL_SYMMETRIC));
    NCCL_OK(ncclCommWindowRegister(comms[i], r.rsSend, n * Capacity, &r.rsWindow, NCCL_WIN_COLL_SYMMETRIC));
  }
  NCCL_OK(ncclGroupEnd());
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaMultimem = true;
  reqs.lsaBarrierCount = MaxCtas + 1;
  NCCL_OK(ncclGroupStart());
  for (int i = 0; i < n; ++i) {
    CUDA_OK(cudaSetDevice(i));
    NCCL_OK(ncclDevCommCreate(comms[i], &reqs, &ranks[i].dev));
  }
  NCCL_OK(ncclGroupEnd());
  int* bad[8];
  for(int i=0;i<n;i++){
    CUDA_OK(cudaSetDevice(i));
    CUDA_OK(cudaMalloc(&bad[i],4));
    CUDA_OK(cudaMemset(bad[i],0,4));
  }
  puts("n,cta,mode,round,rank,op,channel,sm,start,end");
  for(int c:{1,2,4,3}){
    if(n==8 && c>2) continue;
    for(int m:{1,2,3}){
      if (pairCtas && (m != 3 || c != pairCtas)) continue;
      auto fill=[&](int i,int check){
        auto& r=ranks[i];
        data<<<512,256,0,r.stream>>>((BF*)r.agSend,(BF*)r.rsSend,(BF*)r.agRecv,(BF*)r.rsRecv,i,n,Capacity/2,check,c*3+m,bad[i]);
        CUDA_OK(cudaStreamSynchronize(r.stream));
      };
      for(int i=0;i<n;i++){
        CUDA_OK(cudaSetDevice(i));
        fill(i,0);
      }
      for(int i=0;i<n;i++){
        CUDA_OK(cudaSetDevice(i));
        auto& r=ranks[i];
        NCCL_OK(ncclMultimemStartEx(r.queue,2*rounds,r.comm,&r.dev,c,r.stream,r.launched,m==3?rounds:0,0,0,0));
        ncclMultimemTask_t rs{r.rsSend,r.rsRecv,Capacity/2,ncclBfloat16,ncclSum,ncclMultimemRS};
        ncclMultimemTask_t ag{r.agSend,r.agRecv,Capacity/2,ncclBfloat16,ncclSum,ncclMultimemAG};
        for(int op:{2,1}) if(m&op) for(int j=0;j<rounds;j++){
          uint32_t t;
          NCCL_OK(ncclMultimemSubmit(r.queue,op==2?&rs:&ag,&t));
          REQUIRE(t==1+j+(op==1 && m==3?rounds:0));
        }
        NCCL_OK(ncclMultimemStop(r.queue));
      }
      for(int i=0;i<n;i++){
        CUDA_OK(cudaSetDevice(i));
        auto& r=ranks[i];
        CUDA_OK(cudaStreamSynchronize(r.stream));
        fill(i,m);
        int err;
        CUDA_OK(cudaMemcpy(&err,bad[i],4,cudaMemcpyDeviceToHost));
        REQUIRE(!err);
        for(int op:{2,1}) if(m&op) for(int j=0;j<rounds;j++) for(int k=0;k<c;k++){
          Trace tr{};
          unsigned t=1+j+(op==1 && m==3?rounds:0);
          NCCL_OK(ncclMultimemTrace(r.queue,t,k,&tr));
          REQUIRE(tr.ticket==t && tr.end>tr.start);
          printf("%d,%d,%d,%d,%d,%d,%d,%u,%" PRIu64 ",%" PRIu64 "\n",n,c,m,j,i,op,k,tr.sm,tr.start,tr.end);
        }
      }
      fflush(stdout);
      fprintf(stderr,"PASS n=%d cta=%d mode=%d\n",n,c,m);
    }
  }
  NCCL_OK(ncclGroupStart());
  for (int i = 0; i < n; ++i) {
    CUDA_OK(cudaSetDevice(i));
    NCCL_OK(ncclDevCommDestroy(comms[i], &ranks[i].dev));
  }
  NCCL_OK(ncclGroupEnd());
  for (int i = 0; i < n; ++i) {
    CUDA_OK(cudaSetDevice(i));
    auto& r = ranks[i];
    NCCL_OK(ncclCommWindowDeregister(comms[i], r.agWindow));
    NCCL_OK(ncclCommWindowDeregister(comms[i], r.rsWindow));
    NCCL_OK(ncclMemFree(r.agRecv));
    NCCL_OK(ncclMemFree(r.rsSend));
    CUDA_OK(cudaFree(r.agSend));
    CUDA_OK(cudaFree(r.rsRecv));
    CUDA_OK(cudaFreeHost(r.queue));
    CUDA_OK(cudaStreamDestroy(r.stream));
    CUDA_OK(cudaStreamSynchronize(r.compute));
    CUDA_OK(cudaStreamDestroy(r.compute));
    CUDA_OK(cudaEventDestroy(r.launched));
    NCCL_OK(ncclCommDestroy(comms[i]));
  }
}
