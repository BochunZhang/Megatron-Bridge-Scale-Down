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
thread_local CUfunction placeholder, waiter;
thread_local CUcontext owner;
thread_local bool atTail;

void insert(Instr* instruction, unsigned value) {
  nvbit_insert_call(instruction, "pause_edge", IPOINT_BEFORE);
  nvbit_add_call_arg_const_val64(instruction, flagAddress);
  nvbit_add_call_arg_const_val64(instruction, edges[value]);
  nvbit_add_call_arg_const_val32(instruction, value);
  std::fprintf(stderr, "NVBIT_SITE value=%u offset=%x sass=%s\n", value,
               instruction->getOffset(), instruction->getSass());
}

bool opcode(Instr* i, const char* name) {
  return !std::strcmp(i->getOpcodeShort(), name);
}

// Locate the Stream return by the two timestamp stores at the end of
// waitWorkers. The last, unconditional EXIT is for source-level stores.
// Earlier returns include timeout, non-leader lanes and !stamp.
void instrumentWait(const std::vector<Instr*>& code) {
  Instr* site = nullptr;
  for (size_t i = 1; i + 2 < code.size(); ++i) {
    if (!opcode(code[i], "EXIT") || !code[i]->hasPred() ||
        !opcode(code[i-1], "STG") || !opcode(code[i+1], "STG") ||
        !opcode(code[i+2], "EXIT") || code[i+2]->hasPred()) continue;
    if (site) {
      std::fprintf(stderr, "Ambiguous waitWorkers exit\n");
      std::exit(72);
    }
    site = code[i];
  }
  if (!site) {
    std::fprintf(stderr, "Missing waitWorkers Stream exit\n");
    std::exit(72);
  }
  nvbit_insert_call(site, "pause_tail", IPOINT_BEFORE);
  nvbit_add_call_arg_guard_pred_val(site);
  nvbit_add_call_arg_const_val64(site, flagAddress);
  nvbit_add_call_arg_const_val64(site, edges[1]);
  std::fprintf(stderr, "NVBIT_SITE value=1 offset=%x sass=%s\n", site->getOffset(), site->getSass());
}
}

extern "C" __attribute__((visibility("default"))) void registerPauseEdges(
    uint64_t flag, uint64_t set, uint64_t clear, unsigned tail) {
  if (flagAddress || !flag || !set || !clear) std::abort();
  flagAddress = flag;
  edges[1] = set;
  edges[0] = clear;
  atTail = tail != 0;
}

void nvbit_at_init() {
  std::fprintf(stderr, "NVBIT_PAUSE_TOOL_LOADED\n");
}

void nvbit_at_cuda_event(CUcontext ctx, int exiting, nvbit_api_cuda_t id,
                         const char*, void* params, CUresult*) {
  if (exiting || !flagAddress) return;
  CUfunction f;
  unsigned block;
  if (id == API_CUDA_cuLaunchKernel || id == API_CUDA_cuLaunchKernel_ptsz) {
    auto* p = static_cast<cuLaunchKernel_params*>(params);
    f = p->f;
    if (p->gridDimX!=1 || p->gridDimY!=1 || p->gridDimZ!=1 || p->blockDimY!=1 || p->blockDimZ!=1) return;
    block = p->blockDimX;
  } else if (id == API_CUDA_cuLaunchKernelEx || id == API_CUDA_cuLaunchKernelEx_ptsz) {
    auto* p = static_cast<cuLaunchKernelEx_params*>(params);
    f = p->f;
    auto* cfg = p->config;
    if (cfg->gridDimX!=1 || cfg->gridDimY!=1 || cfg->gridDimZ!=1 || cfg->blockDimY!=1 || cfg->blockDimZ!=1) return;
    block = cfg->blockDimX;
  } else return;
  if (owner && ctx != owner) return;
  if (atTail && block == 32) {
    if (!waiter) {
      const char* name = nvbit_get_func_name(ctx, f, true);
      if (!name || !std::strstr(name, "11waitWorkersE")) return;
      owner = ctx;
      waiter = f;
      std::fprintf(stderr, "NVBIT_TARGET waitWorkers\n");
      instrumentWait(nvbit_get_instrs(ctx, f));
    }
    if (f == waiter) nvbit_enable_instrumented(ctx, f, true, false);
    return;
  }
  if (block != 1 || (placeholder && f != placeholder)) return;
  if (!placeholder) {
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
    placeholder = f;
    owner = ctx;
    std::fprintf(stderr, "NVBIT_TARGET pausePlaceholder\n");
    if (!atTail) insert(code.front(), 1);
    insert(last, 0);
  }
  nvbit_enable_instrumented(ctx, f, true, false);
}
