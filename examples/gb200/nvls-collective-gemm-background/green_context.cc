// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#if CUDA_VERSION < 13010
#error "Splitting distinct green context SM partitions requires CUDA 13.1 or newer"
#endif

namespace {
constexpr unsigned int kMaxPartitions = 3;
#if CUDA_VERSION >= 13020
constexpr unsigned int kBackfill = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
#else
constexpr unsigned int kBackfill = CU_DEV_SM_RESOURCE_SPLIT_BACKFILL;
#endif
}  // namespace

extern "C" CUresult gb200_create_green_streams(
    int ordinal, unsigned int partition_count, const unsigned int* requested_sms,
    unsigned int stream_count, const unsigned int* stream_partitions, const int* priorities,
    CUgreenCtx* contexts, CUstream* streams, unsigned int* actual_sms) {
  if (partition_count == 0 || partition_count > kMaxPartitions) return CUDA_ERROR_INVALID_VALUE;
  CUdevice device;
  CUresult result = cuDeviceGet(&device, ordinal);
  if (result != CUDA_SUCCESS) return result;

  CUdevResource full{};
  result = cuDeviceGetDevResource(device, &full, CU_DEV_RESOURCE_TYPE_SM);
  if (result != CUDA_SUCCESS) return result;

  CU_DEV_SM_RESOURCE_GROUP_PARAMS params[kMaxPartitions]{};
  for (unsigned int i = 0; i < partition_count; ++i) {
    params[i].smCount = requested_sms[i];
    params[i].flags = kBackfill;
    if (requested_sms[i] != 0 && requested_sms[i] < full.sm.smCoscheduledAlignment) {
      // Retain cluster support when the requested partition is smaller than the device default.
      params[i].coscheduledSmCount = requested_sms[i] >= 4 ? 4 : 2;
      params[i].preferredCoscheduledSmCount = params[i].coscheduledSmCount;
    }
  }

  // A final group with smCount=0 takes the remaining SMs. A single split
  // keeps all partitions disjoint.
  CUdevResource partitions[kMaxPartitions]{};
  result = cuDevSmResourceSplit(partitions, partition_count, &full, nullptr, 0, params);
  if (result != CUDA_SUCCESS) return result;
  unsigned int assigned_sms = 0;
  for (unsigned int i = 0; i < partition_count; ++i) {
    CUdevResourceDesc descriptor;
    result = cuDevResourceGenerateDesc(&descriptor, &partitions[i], 1);
    if (result != CUDA_SUCCESS) return result;
    result = cuGreenCtxCreate(&contexts[i], descriptor, device, CU_GREEN_CTX_DEFAULT_STREAM);
    if (result != CUDA_SUCCESS) return result;
    CUdevResource actual{};
    result = cuGreenCtxGetDevResource(contexts[i], &actual, CU_DEV_RESOURCE_TYPE_SM);
    if (result != CUDA_SUCCESS) return result;
    actual_sms[i] = actual.sm.smCount;
    if (actual_sms[i] == 0 || (requested_sms[i] != 0 && actual_sms[i] != requested_sms[i])) {
      return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
    }
    assigned_sms += actual_sms[i];
  }
  if (requested_sms[partition_count - 1] == 0 && assigned_sms != full.sm.smCount) {
    return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
  }
  for (unsigned int i = 0; i < stream_count; ++i) {
    result = cuGreenCtxStreamCreate(&streams[i], contexts[stream_partitions[i]], CU_STREAM_NON_BLOCKING, priorities[i]);
    if (result != CUDA_SUCCESS) return result;
  }
  return CUDA_SUCCESS;
}

extern "C" CUresult gb200_destroy_green_streams(
    unsigned int partition_count, const CUgreenCtx* contexts, unsigned int stream_count, const CUstream* streams) {
  CUresult result = CUDA_SUCCESS;
  for (unsigned int i = 0; i < stream_count; ++i) {
    if (streams[i] == nullptr) continue;
    const CUresult sync = cuStreamSynchronize(streams[i]);
    const CUresult destroy = cuStreamDestroy(streams[i]);
    if (result == CUDA_SUCCESS) result = sync == CUDA_SUCCESS ? destroy : sync;
  }
  for (unsigned int i = 0; i < partition_count; ++i) {
    if (contexts[i] == nullptr) continue;
    const CUresult destroy = cuGreenCtxDestroy(contexts[i]);
    if (result == CUDA_SUCCESS) result = destroy;
  }
  return result;
}
