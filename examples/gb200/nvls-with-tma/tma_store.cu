// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// One CTA on one device. Include shared tile production and synchronization.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); exit(1); } } while (0)

constexpr int bytes = 128 << 20;

template<int Stages, bool Read>
__global__ void storeTiles(uint4* dst, int tileBytes, int epoch) {
  extern __shared__ uint4 scratch[];
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int packs = tileBytes / sizeof(uint4);
  int stage = 0;
  for (int t = warp; t < bytes / tileBytes; t += blockDim.x / 32) {
    uint4* src = scratch + (warp * Stages + stage) * packs;
    for (int i = lane; i < packs; i += 32) {
      unsigned v = t * packs + i + epoch;
      src[i] = make_uint4(v, v, v, v);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (!lane) {
      unsigned addr = __cvta_generic_to_shared(src);
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
                   "cp.async.bulk.commit_group;" ::
                   "l"(__cvta_generic_to_global(dst + t * packs)), "r"(addr), "r"(tileBytes) : "memory");
      if constexpr (Read)
        asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(Stages - 1) : "memory");
      else
        asm volatile("cp.async.bulk.wait_group %0;" :: "n"(Stages - 1) : "memory");
    }
    __syncwarp();
    stage = (stage + 1) % Stages;
  }
  if (!lane) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  __syncwarp();
}

__global__ void validate(uint4* dst, unsigned* bad, int epoch) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes / 16; i += gridDim.x * blockDim.x) {
    uint4 v = dst[i];
    unsigned expected = i + epoch;
    if (v.x != expected || v.y != expected || v.z != expected || v.w != expected)
      atomicExch(bad, 1u);
  }
}

template<int S, bool Read>
void run(uint4* dst, unsigned* bad, int warps, int tile, int limit, cudaEvent_t begin, cudaEvent_t end) {
  int size = tile * S * warps;
  if (size > limit) return;
  CHECK(cudaFuncSetAttribute(storeTiles<S, Read>, cudaFuncAttributeMaxDynamicSharedMemorySize, size));
  CHECK(cudaMemset(dst, 0xff, bytes));
  CHECK(cudaMemset(bad, 0, sizeof(unsigned)));
  float times[5];
  for (int i = 0; i < 10; ++i) {
    if (i >= 5) CHECK(cudaEventRecord(begin));
    storeTiles<S, Read><<<1, 32 * warps, size>>>(dst, tile, i);
    if (i >= 5) {
      CHECK(cudaEventRecord(end));
      CHECK(cudaEventSynchronize(end));
      CHECK(cudaEventElapsedTime(&times[i - 5], begin, end));
    }
    CHECK(cudaGetLastError());
  }
  validate<<<256, 256>>>(dst, bad, 9);
  unsigned failed;
  CHECK(cudaMemcpy(&failed, bad, sizeof(unsigned), cudaMemcpyDeviceToHost));
  if (failed) {
    fprintf(stderr, "Validation failed: w%d tile%d s%d read%d\n", warps, tile, S, Read);
    exit(2);
  }
  std::sort(times, times + 5);
  printf("%d,%d,%d,%s,%d,%.3f,%.3f\n", warps, tile, S, Read ? "read" : "full",
         size, times[2] * 1000, bytes / (times[2] * 1e6));
  fflush(stdout);
}

int main() {
  uint4* dst;
  unsigned* bad;
  int limit;
  cudaEvent_t begin, end;
  CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  CHECK(cudaMalloc(&dst, bytes));
  CHECK(cudaMalloc(&bad, sizeof(unsigned)));
  CHECK(cudaEventCreate(&begin));
  CHECK(cudaEventCreate(&end));
  puts("warps,tile_bytes,stages,wait,smem_bytes,median_us,store_GBs");
  for (int warps : {12, 8, 16, 4, 2, 1}) {
    for (int tile : {4096, 2048, 1024, 8192, 512, 256, 128}) {
#define DEPTH(S) run<S, false>(dst, bad, warps, tile, limit, begin, end); \
                 run<S, true>(dst, bad, warps, tile, limit, begin, end)
      DEPTH(1);
      DEPTH(2);
      DEPTH(3);
      DEPTH(4);
      DEPTH(6);
      DEPTH(8);
#undef DEPTH
    }
  }
  CHECK(cudaEventDestroy(begin));
  CHECK(cudaEventDestroy(end));
  CHECK(cudaFree(bad));
  CHECK(cudaFree(dst));
}
