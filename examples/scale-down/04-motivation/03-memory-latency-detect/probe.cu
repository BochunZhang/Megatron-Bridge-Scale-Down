// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// One writer per warp. Published samples are immutable until the host joins
// the probe stream and finishes draining the current replay.
#include <cuda/atomic>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr unsigned kBlocks = 2;
constexpr unsigned kWarps = 2;
constexpr unsigned kBatch = 32;
constexpr unsigned kStride = 128;

struct alignas(16) Sample {
  uint64_t begin_ns, end_ns, begin_cycles, end_cycles;
};

struct WarpInfo {
  uint32_t count, first_sm, last_sm, truncated;
};

static_assert(sizeof(Sample) == 4 * sizeof(uint64_t));
static_assert(sizeof(WarpInfo) == 4 * sizeof(uint32_t));

__device__ __forceinline__ uint32_t sm_id() {
  uint32_t sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  return sm;
}

// Each row of order must be a permutation of [0, slots). Connect the
// permuted slots in a cycle, storing actual device addresses, not indices.
__global__ void link_chains(char* storage, const uint32_t* order, uint32_t slots, uint64_t* heads) {
  const size_t row = size_t(blockIdx.y) * slots;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= slots) return;
  char* base = storage + row * kStride;
  auto* here = reinterpret_cast<uint64_t*>(base + size_t(order[row + i]) * kStride);
  const size_t next = order[row + (i + 1 == slots ? 0 : i + 1)];
  *here = reinterpret_cast<uint64_t>(base + next * kStride);
  if (i == 0) heads[blockIdx.y] = reinterpret_cast<uint64_t>(here);
}

__device__ __forceinline__ Sample timed_read(uint64_t& address) {
  Sample s;
  // The null check makes the stop clock depend on the returned pointer.
  // Inspect SASS per build, including ordering of the start clock and LDG.
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      ".reg .u64 t0, t1, c0, c1, next;\n\t"
      "mov.u64 t0, %%globaltimer;\n\t"
      "mov.u64 c0, %%clock64;\n\t"
      "ld.global.cg.u64 next, [%0];\n\t"
      "setp.eq.u64 p, next, 0;\n\t"
      "@p trap;\n\t"
      "mov.u64 c1, %%clock64;\n\t"
      "mov.u64 t1, %%globaltimer;\n\t"
      "mov.u64 %0, next;\n\t"
      "mov.u64 %1, t0;\n\t"
      "mov.u64 %2, t1;\n\t"
      "mov.u64 %3, c0;\n\t"
      "mov.u64 %4, c1;\n\t"
      "}"
      : "+l"(address), "=l"(s.begin_ns), "=l"(s.end_ns), "=l"(s.begin_cycles), "=l"(s.end_cycles)
      :
      : "memory");
  return s;
}

// Each CTA reserves more than half an SM's shared memory on GB200.
constexpr unsigned kReserve = 128 * 1024;
constexpr unsigned kCountStride = 32;
using Published = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;
using Stop = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;

__global__ void edroProbe(uint64_t* heads, Sample* samples, WarpInfo* info, uint32_t capacity,
                          uint32_t* counts, uint32_t* stop) {
  __shared__ Sample batch[kWarps][kBatch];
  const unsigned warp = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  const unsigned id = blockIdx.x * kWarps + warp;
  const unsigned first_sm = sm_id();
  uint64_t address = 0;
  if (lane == 0) address = heads[id];
  uint32_t count = 0;
  bool done = false;
  while (count < capacity && !done) {
    if (lane == 0) {
#pragma unroll 1
      for (unsigned i = 0; i < kBatch; ++i) {
        const Sample s = timed_read(address);
        batch[warp][i] = s;
      }
    }
    __syncwarp();
    samples[size_t(id) * capacity + count + lane] = batch[warp][lane];
    __syncwarp();
    count += kBatch;
    // All 32 lanes wrote their record before the release. The host never
    // reads past this prefix, even if later batches are already in flight.
    if (lane == 0) {
      Published(counts[id * kCountStride]).store(count, cuda::memory_order_release);
      done = Stop(*stop).load(cuda::memory_order_acquire) != 0;
    }
    done = __shfl_sync(0xffffffff, static_cast<unsigned>(done), 0) != 0;
  }
  if (lane == 0) {
    heads[id] = address;
    info[id] = {count, first_sm, sm_id(), static_cast<unsigned>(!done)};
  }
}

__global__ void edroStamp(uint64_t* time_ns) {
  uint64_t now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) : : "memory");
  *time_ns = now;
}

__global__ void edroStop(uint32_t* stop) {
  Stop(*stop).store(1, cuda::memory_order_release);
}
}  // namespace

extern "C" cudaError_t edro_init(char* storage, const uint32_t* order, uint32_t slots, uint64_t* heads,
                                  cudaStream_t stream) {
  if (!storage || !order || !heads || !slots || reinterpret_cast<uintptr_t>(storage) % kStride != 0) {
    return cudaErrorInvalidValue;
  }
  cudaError_t rc = cudaFuncSetAttribute(edroProbe, cudaFuncAttributeMaxDynamicSharedMemorySize, kReserve);
  if (rc != cudaSuccess) return rc;
  int active = 0;
  rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, edroProbe, 64, kReserve);
  if (rc != cudaSuccess) return rc;
  if (active != 1) return cudaErrorInvalidConfiguration;
  link_chains<<<dim3(1 + (slots - 1) / 256, kBlocks * kWarps), 256, 0, stream>>>(storage, order, slots, heads);
  return cudaGetLastError();
}

extern "C" cudaError_t edro_probe(uint64_t* heads, uint64_t* samples, uint32_t* info, uint32_t capacity,
                                  uint32_t* counts, uint32_t* stop, cudaStream_t stream) {
  if (!heads || !samples || !info || !counts || !stop || !capacity || capacity % kBatch != 0 ||
      reinterpret_cast<uintptr_t>(samples) % alignof(Sample) != 0) {
    return cudaErrorInvalidValue;
  }
  void *mapped_samples = nullptr, *mapped_counts = nullptr;
  cudaError_t rc = cudaHostGetDevicePointer(&mapped_samples, samples, 0);
  if (rc != cudaSuccess) return rc;
  rc = cudaHostGetDevicePointer(&mapped_counts, counts, 0);
  if (rc != cudaSuccess) return rc;
  edroProbe<<<kBlocks, 32 * kWarps, kReserve, stream>>>(
      heads, static_cast<Sample*>(mapped_samples), reinterpret_cast<WarpInfo*>(info), capacity,
      static_cast<uint32_t*>(mapped_counts), stop);
  return cudaGetLastError();
}

extern "C" void edro_counts(uint32_t* counts, uint32_t* snapshot) {
  for (unsigned i = 0; i < kBlocks * kWarps; ++i) {
    snapshot[i] = Published(counts[i * kCountStride]).load(cuda::memory_order_acquire);
  }
}

extern "C" cudaError_t edro_stop(uint32_t* stop, cudaStream_t stream) {
  edroStop<<<1, 1, 0, stream>>>(stop);
  return cudaGetLastError();
}

extern "C" cudaError_t edro_stamp(uint64_t* time_ns, cudaStream_t stream) {
  edroStamp<<<1, 1, 0, stream>>>(time_ns);
  return cudaGetLastError();
}

extern "C" cudaError_t edro_l2_size(int device, int* bytes) {
  return cudaDeviceGetAttribute(bytes, cudaDevAttrL2CacheSize, device);
}
