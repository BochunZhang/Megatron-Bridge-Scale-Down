// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include "nvbit_tool.h"
#include "nvbit.h"

// The host registers GPU 0's stable addresses once before an isolated warmup.
// Do not synchronize inside the callback: peers may be awaiting another launch.
namespace {
thread_local uint64_t flagAddress, edges[2];
thread_local CUfunction target;
thread_local CUcontext owner;

void insert(Instr* instruction, unsigned value) {
  nvbit_insert_call(instruction, "pause_edge", IPOINT_BEFORE);
  nvbit_add_call_arg_const_val64(instruction, flagAddress);
  nvbit_add_call_arg_const_val64(instruction, edges[value]);
  nvbit_add_call_arg_const_val32(instruction, value);
  std::fprintf(stderr, "NVBIT_SITE value=%u offset=%x sass=%s\n", value,
               instruction->getOffset(), instruction->getSass());
}
}

extern "C" __attribute__((visibility("default"))) void registerPauseEdges(
    uint64_t flag, uint64_t set, uint64_t clear) {
  if (flagAddress || !flag || !set || !clear) std::abort();
  flagAddress = flag;
  edges[1] = set;
  edges[0] = clear;
}

void nvbit_at_init() {
  std::fprintf(stderr, "NVBIT_PAUSE_TOOL_LOADED\n");
}

void nvbit_at_cuda_event(CUcontext ctx, int exiting, nvbit_api_cuda_t id,
                         const char*, void* params, CUresult*) {
  if (exiting || !flagAddress) return;
  CUfunction f;
  unsigned grid, block;
  if (id == API_CUDA_cuLaunchKernel || id == API_CUDA_cuLaunchKernel_ptsz) {
    auto* p = static_cast<cuLaunchKernel_params*>(params);
    f = p->f;
    grid = p->gridDimX | p->gridDimY | p->gridDimZ;
    block = p->blockDimX | p->blockDimY | p->blockDimZ;
  } else if (id == API_CUDA_cuLaunchKernelEx || id == API_CUDA_cuLaunchKernelEx_ptsz) {
    auto* p = static_cast<cuLaunchKernelEx_params*>(params);
    f = p->f;
    grid = p->config->gridDimX | p->config->gridDimY | p->config->gridDimZ;
    block = p->config->blockDimX | p->config->blockDimY | p->config->blockDimZ;
  } else return;
  if (grid != 1 || block != 1) return;
  if (target && (ctx != owner || f != target)) return;
  if (!target) {
    const char* name = nvbit_get_func_name(ctx, f, true);
    if (!name || std::strcmp(name, "pausePlaceholder")) return;
    const auto& code = nvbit_get_instrs(ctx, f);
    Instr* last = nullptr;
    for (auto* inst : code) {
      if (std::strcmp(inst->getOpcodeShort(), "EXIT")) continue;
      if (last || inst->hasPred()) {
        std::fprintf(stderr, "NVBIT_UNSUPPORTED_EXIT_LAYOUT\n");
        std::exit(71);
      }
      last = inst;
    }
    if (!last || code.empty() || last == code.front()) {
      std::fprintf(stderr, "NVBIT_UNSUPPORTED_EXIT_LAYOUT\n");
      std::exit(71);
    }
    target = f;
    owner = ctx;
    std::fprintf(stderr, "NVBIT_TARGET pausePlaceholder\n");
    insert(code.front(), 1);
    insert(last, 0);
  }
  nvbit_enable_instrumented(ctx, f, true, false);
}
