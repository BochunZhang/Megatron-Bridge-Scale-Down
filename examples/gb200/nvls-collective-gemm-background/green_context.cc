// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#include <algorithm>
#include <vector>

#if CUDA_VERSION < 13000
#error "This green context helper requires CUDA 13.0 or newer"
#endif

namespace {
constexpr unsigned int kMaxPartitions = 3;

void resolve_sm_counts(unsigned int partition_count, const int* requested_sms, unsigned int granularity,
                       unsigned int* partition_sms) {
  for (unsigned int i = 0; i < partition_count; ++i) {
    const int requested = requested_sms[i];
    if (requested < 0) {
      // Negative counts carry the selected NCCL CTA count. Round up to a CUDA SM group.
      const unsigned int minimum = -requested;
      partition_sms[i] = (minimum + granularity - 1) / granularity * granularity;
    } else {
      partition_sms[i] = requested;
    }
  }
}

CUresult describe_legacy_partitions(const CUdevResource& full, unsigned int partition_count,
                                    const int* requested_sms, unsigned int* partition_sms,
                                    CUdevResourceDesc* descriptors, bool* relaxed_coscheduling) {
  const unsigned int alignment = full.sm.smCoscheduledAlignment;
  if (alignment == 0) return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
  const unsigned int minimum = std::max(full.sm.minSmPartitionSize, alignment);
  unsigned int group_sms = (minimum + alignment - 1) / alignment * alignment;
  unsigned int flags = 0;
  const bool needs_fine_groups = std::any_of(
      requested_sms, requested_sms + partition_count,
      [group_sms](int count) { return count % static_cast<int>(group_sms) != 0; });
  if (needs_fine_groups) {
    // Ask the driver for the smallest group with the cluster alignment relaxed.
    flags = CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING;
    CUdevResource smallest{};
    unsigned int found = 1;
    CUresult result = cuDevSmResourceSplitByCount(&smallest, &found, &full, nullptr, flags, 1);
    if (result != CUDA_SUCCESS) return result;
    if (found != 1 || smallest.sm.smCount == 0) return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
    group_sms = smallest.sm.smCount;
    *relaxed_coscheduling = true;
  }
  resolve_sm_counts(partition_count, requested_sms, group_sms, partition_sms);
  const bool use_remaining = partition_sms[partition_count - 1] == 0;
  const unsigned int reserved_count = partition_count - (use_remaining ? 1 : 0);

  unsigned int reserved_sms = 0;
  for (unsigned int i = 0; i < reserved_count; ++i) {
    const unsigned int count = partition_sms[i];
    if (count == 0 || count % group_sms != 0 || count > full.sm.smCount - reserved_sms) {
      return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
    }
    reserved_sms += count;
  }
  if (reserved_sms == 0 || (use_remaining && reserved_sms == full.sm.smCount)) {
    return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
  }

  // Build each reserved partition from disjoint groups returned by one split.
  // For example, AG=4 and RS=6 take two and three two-SM groups respectively.
  const unsigned int groups_needed = reserved_sms / group_sms;
  unsigned int groups_found = groups_needed;
  std::vector<CUdevResource> groups(groups_needed);
  CUdevResource remaining{};
  CUresult result = cuDevSmResourceSplitByCount(groups.data(), &groups_found, &full,
                                               use_remaining ? &remaining : nullptr, flags, group_sms);
  if (result != CUDA_SUCCESS) return result;
  if (groups_found != groups_needed) return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
  for (const auto& group : groups) {
    if (group.sm.smCount != group_sms) return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
  }

  unsigned int first_group = 0;
  for (unsigned int i = 0; i < reserved_count; ++i) {
    const unsigned int count = partition_sms[i] / group_sms;
    result = cuDevResourceGenerateDesc(&descriptors[i], groups.data() + first_group, count);
    if (result != CUDA_SUCCESS) return result;
    first_group += count;
  }
  if (use_remaining) {
    result = cuDevResourceGenerateDesc(&descriptors[reserved_count], &remaining, 1);
  }
  return result;
}

#if CUDA_VERSION >= 13010
using SplitGroups = decltype(&cuDevSmResourceSplit);

CUresult describe_explicit_partitions(SplitGroups split, const CUdevResource& full, unsigned int partition_count,
                                      const unsigned int* requested_sms, CUdevResourceDesc* descriptors) {
  CU_DEV_SM_RESOURCE_GROUP_PARAMS params[kMaxPartitions]{};
  unsigned int remaining_sms = full.sm.smCount;
  for (unsigned int i = 0; i < partition_count; ++i) {
    const unsigned int count = requested_sms[i] == 0 ? remaining_sms : requested_sms[i];
    if (count < 2 || count > remaining_sms) return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
    remaining_sms -= count;
    params[i].smCount = requested_sms[i];
    params[i].flags = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
    if (count < full.sm.smCoscheduledAlignment) {
      // Retain cluster support when the requested partition is smaller than the device default.
      params[i].coscheduledSmCount = count >= 4 ? 4 : 2;
      params[i].preferredCoscheduledSmCount = params[i].coscheduledSmCount;
    }
  }

  // A final group with smCount=0 takes the remaining SMs. A single split
  // keeps all partitions disjoint.
  CUdevResource partitions[kMaxPartitions]{};
  CUresult result = split(partitions, partition_count, &full, nullptr, 0, params);
  if (result != CUDA_SUCCESS) return result;
  for (unsigned int i = 0; i < partition_count; ++i) {
    result = cuDevResourceGenerateDesc(&descriptors[i], &partitions[i], 1);
    if (result != CUDA_SUCCESS) return result;
  }
  return CUDA_SUCCESS;
}
#endif

CUresult describe_partitions(const CUdevResource& full, unsigned int partition_count,
                             const int* requested_sms, unsigned int* partition_sms,
                             CUdevResourceDesc* descriptors, bool* relaxed_coscheduling) {
#if CUDA_VERSION >= 13010
  int driver_version = 0;
  CUresult result = cuDriverGetVersion(&driver_version);
  if (result != CUDA_SUCCESS) return result;
  if (driver_version >= 13010) {
    // Resolve the newer symbol at runtime so the helper also loads on a CUDA 13.0 driver.
    void* split = nullptr;
    result = cuGetProcAddress("cuDevSmResourceSplit", &split, 13010, CU_GET_PROC_ADDRESS_DEFAULT, nullptr);
    if (result != CUDA_SUCCESS) return result;
    if (split != nullptr) {
      // Explicit CUDA 13.1+ partitions can be as small as two SMs.
      resolve_sm_counts(partition_count, requested_sms, 2, partition_sms);
      return describe_explicit_partitions(reinterpret_cast<SplitGroups>(split), full, partition_count,
                                          partition_sms, descriptors);
    }
  }
#endif
  return describe_legacy_partitions(full, partition_count, requested_sms, partition_sms, descriptors,
                                    relaxed_coscheduling);
}
}  // namespace

extern "C" CUresult gb200_create_green_streams(
    int ordinal, unsigned int partition_count, const int* requested_sms,
    unsigned int stream_count, const unsigned int* stream_partitions, const int* priorities,
    CUgreenCtx* contexts, CUstream* streams, unsigned int* actual_sms, bool* relaxed_coscheduling) {
  if (partition_count == 0 || partition_count > kMaxPartitions) return CUDA_ERROR_INVALID_VALUE;
  CUdevice device;
  CUresult result = cuDeviceGet(&device, ordinal);
  if (result != CUDA_SUCCESS) return result;

  CUdevResource full{};
  result = cuDeviceGetDevResource(device, &full, CU_DEV_RESOURCE_TYPE_SM);
  if (result != CUDA_SUCCESS) return result;

  CUdevResourceDesc descriptors[kMaxPartitions]{};
  unsigned int partition_sms[kMaxPartitions]{};
  *relaxed_coscheduling = false;
  result = describe_partitions(full, partition_count, requested_sms, partition_sms, descriptors, relaxed_coscheduling);
  if (result != CUDA_SUCCESS) return result;
  unsigned int assigned_sms = 0;
  for (unsigned int i = 0; i < partition_count; ++i) {
    result = cuGreenCtxCreate(&contexts[i], descriptors[i], device, CU_GREEN_CTX_DEFAULT_STREAM);
    if (result != CUDA_SUCCESS) return result;
    CUdevResource actual{};
    result = cuGreenCtxGetDevResource(contexts[i], &actual, CU_DEV_RESOURCE_TYPE_SM);
    if (result != CUDA_SUCCESS) return result;
    actual_sms[i] = actual.sm.smCount;
    if (actual_sms[i] == 0 || (partition_sms[i] != 0 && actual_sms[i] != partition_sms[i])) {
      return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
    }
    assigned_sms += actual_sms[i];
  }
  if (partition_sms[partition_count - 1] == 0 && assigned_sms != full.sm.smCount) {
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
