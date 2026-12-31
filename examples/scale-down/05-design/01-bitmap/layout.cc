// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Linked into the private probe only. Use the SDK's LSA picker for one
// aligned out-of-place BF16 work item, before we record the persistent Plan.
#include "comm.h"
#include "tuning/sym_model/model.h"

extern "C" __attribute__((visibility("default")))
int ncclBitmapModelCtas(ncclComm_t comm, int rs, size_t bytes) {
  ncclTuningInput_t input{};
  input.comm = comm;
  input.func = rs ? ncclFuncReduceScatter : ncclFuncAllGather;
  input.datatype = ncclBfloat16;
  input.redOp = ncclSum;
  input.nWorks = 1;
  input.count = input.countMax = bytes / 2;
  input.nBytes = bytes;
  input.symAligned16B = true;
  input.winRegType = rs ? ncclSymSendRegRecvNonreg : ncclSymSendNonregRecvReg;
  input.minCTAs = comm->config.minCTAs;
  input.maxCTAs = comm->config.maxCTAs;
  auto kernel = rs ? ncclSymkKernelId_ReduceScatter_LDMC : ncclSymkKernelId_AllGather_STMC;
  float timeUs, costUs;
  int blocks = 0;
  if (ncclSymkModelCtasEnvOverride() ||
      ncclSymkLsaModel(&input, kernel, bytes, &timeUs, &costUs, &blocks) != ncclSuccess) return 0;
  return blocks;
}
