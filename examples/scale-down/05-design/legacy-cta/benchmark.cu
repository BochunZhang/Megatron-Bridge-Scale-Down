// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "experiment.cuh"
#include <nccl.h>
#include <nccl_device.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(2); } } while (0)
#define CUDA(x) do { auto e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); std::exit(3); } } while (0)
#define NCCL(x) do { auto e = (x); if (e != ncclSuccess) { std::fprintf(stderr, "%s: %s\n", #x, ncclGetErrorString(e)); std::exit(4); } } while (0)
#define BLAS(x) REQUIRE((x) == CUBLAS_STATUS_SUCCESS)

namespace experiment {
struct Rank {
  ncclComm_t comm;
  ncclDevComm_t dev{};
  ncclWindow_t window;
  char *base, *mc;
  Requests* requests;
  Cursor* cursors;
  Log* log;
  Log result;
  uint4* local;
  float *x, *y;
  cudaStream_t bg, fg;
  Hooks hooks;
  cudaGraphExec_t first, signal, resume;
  cublasHandle_t blas;

  Transfer task(bool rs) const { return {Packs, local, reinterpret_cast<uint4*>(mc), hooks.rank, rs}; }
  void launch(bool rs) {
    Control c{requests, &hooks.signals->mask, &hooks.mc->mask, unsigned(hooks.rank), cursors};
    persistentKernelWithPause<Fast, PAUSE_PARALLEL><<<Blocks, Threads, 0, bg>>>(c, task(rs), hooks);
  }
  void gemm(cudaStream_t stream) {
    BLAS(cublasSetStream(blas, stream));
    float one = 1, zero = 0;
    BLAS(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, Side, Side, Side, &one, x, Side,
                     x, Side, &zero, y, Side));
  }
};

template<class F>
cudaGraphExec_t capture(Requests* requests, cudaStream_t s, F enqueue) {
  CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  enqueue();
  CUDA(cudaGetLastError());
  cudaGraph_t graph;
  CUDA(cudaStreamEndCapture(s, &graph));
  size_t count = 0;
  CUDA(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CUDA(cudaGraphGetNodes(graph, nodes.data(), &count));
  for (auto node : nodes) {
    cudaGraphNodeType type;
    CUDA(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    cudaKernelNodeAttrValue attr{};
    attr.accessPolicyWindow = {requests, sizeof(Requests), 1.f, cudaAccessPropertyPersisting, cudaAccessPropertyNormal};
    CUDA(cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &attr));
    cudaKernelNodeAttrValue actual{};
    CUDA(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &actual));
    REQUIRE(actual.accessPolicyWindow.base_ptr == requests && actual.accessPolicyWindow.num_bytes == sizeof(Requests) &&
            actual.accessPolicyWindow.hitProp == cudaAccessPropertyPersisting);
  }
  cudaGraphExec_t exec;
  CUDA(cudaGraphInstantiate(&exec, graph, 0));
  CUDA(cudaGraphDestroy(graph));
  return exec;
}

void setup(std::vector<Rank>& team, Mode mode) {
  int n = team.size();
  std::vector<ncclComm_t> comms(n);
  NCCL(ncclCommInitAll(comms.data(), n, nullptr));
  const size_t bytes = n * Shard + (32ull << 20);
  for (int i = 0; i < n; ++i) {
    CUDA(cudaSetDevice(i));
    auto& r = team[i];
    r.comm = comms[i];
    cudaDeviceProp props{};
    CUDA(cudaGetDeviceProperties(&props, i));
    REQUIRE(props.major >= 9 && props.concurrentKernels && props.multiProcessorCount > Blocks);
    REQUIRE(props.persistingL2CacheMaxSize >= 65536 && props.accessPolicyMaxWindowSize >= sizeof(Requests));
    CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 65536));
    size_t reserved = 0;
    CUDA(cudaDeviceGetLimit(&reserved, cudaLimitPersistingL2CacheSize));
    REQUIRE(reserved >= sizeof(Requests));
    CUDA(cudaStreamCreateWithFlags(&r.bg, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&r.fg, cudaStreamNonBlocking));
    CUDA(cudaMalloc(&r.requests, sizeof(Requests)));
    CUDA(cudaMalloc(&r.cursors, Blocks * sizeof(Cursor)));
    CUDA(cudaMalloc(&r.log, sizeof(Log)));
    CUDA(cudaMalloc(&r.local, Shard));
    CUDA(cudaMalloc(&r.x, Count * sizeof(float)));
    NCCL(ncclMemAlloc((void**)&r.base, bytes));
    r.y = reinterpret_cast<float*>(r.base + n * Shard);
    if (!i && mode == Gemm) BLAS(cublasCreate(&r.blas));
  }
  NCCL(ncclGroupStart());
  for (int i = 0; i < n; ++i) {
    CUDA(cudaSetDevice(i));
    auto& r = team[i];
    NCCL(ncclCommWindowRegister(r.comm, r.base, bytes, &r.window, NCCL_WIN_COLL_SYMMETRIC));
  }
  NCCL(ncclGroupEnd());
  ncclDevCommRequirements req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.lsaMultimem = true;
  NCCL(ncclGroupStart());
  for (int i = 0; i < n; ++i) {
    CUDA(cudaSetDevice(i));
    NCCL(ncclDevCommCreate(team[i].comm, &req, &team[i].dev));
  }
  NCCL(ncclGroupEnd());
  for (int i = 0; i < n; ++i) {
    CUDA(cudaSetDevice(i));
    auto& r = team[i];
    NCCL(ncclGetMultimemDevicePointer(r.window, 0, r.dev.lsaMultimem, (void**)&r.mc));
    REQUIRE(r.mc && r.dev.lsaSize == n && r.dev.rank == i);
    size_t offset = n * Shard + Count * sizeof(float);
    r.hooks = {reinterpret_cast<Signals*>(r.base + offset), reinterpret_cast<Signals*>(r.mc + offset),
               r.log, i, n, mode};
  }
}

bool yields(Mode mode) { return mode == Gemm || mode == Latency; }

void build(Rank& r, bool rs, unsigned delay) {
  Mode mode = r.hooks.mode;
  bool exit = !r.hooks.rank && yields(mode);
  r.first = capture(r.requests, r.bg, [&] {
    r.launch(rs);
    if (exit) afterExit<<<1, 1, 0, r.bg>>>(r.log);
  });
  if (r.hooks.rank) return;
  r.signal = capture(r.requests, r.fg, [&] {
    spinAndSignal<<<1, 1, 0, r.fg>>>(r.hooks, r.requests, delay);
    if (exit) return;
    waitPaused<<<1, 1, 0, r.fg>>>(r.hooks);
    if (mode == Local) rmsNorm<<<Side, 256, 0, r.fg>>>(r.x, r.y);
    else broadcast<<<128, 256, 0, r.fg>>>(r.x, reinterpret_cast<float*>(r.mc + r.hooks.ranks * Shard));
    restore<<<1, 1, 0, r.fg>>>(mode, r.requests, r.log);
  });
  if (exit) r.resume = capture(r.requests, r.bg, [&] {
    if (mode == Gemm) r.gemm(r.bg);
    restore<<<1, 1, 0, r.bg>>>(mode, r.requests, r.log);
    r.launch(rs);
  });
}

void sync(std::vector<Rank>& team) {
  for (auto& r : team) {
    CUDA(cudaSetDevice(r.hooks.rank));
    CUDA(cudaStreamSynchronize(r.bg));
    CUDA(cudaStreamSynchronize(r.fg));
  }
}

void run(std::vector<Rank>& team, bool rs, int sample, FILE* traceFile) {
  int n = team.size();
  for (auto& r : team) {
    CUDA(cudaSetDevice(r.hooks.rank));
    CUDA(cudaMemsetAsync(r.requests, 0, sizeof(Requests), r.bg));
    CUDA(cudaMemsetAsync(r.cursors, 0, Blocks * sizeof(Cursor), r.bg));
    CUDA(cudaMemsetAsync(r.log, 0, sizeof(Log), r.bg));
    CUDA(cudaMemsetAsync(r.hooks.signals, 0, sizeof(Signals), r.bg));
    CUDA(cudaMemsetAsync(r.y, 0, Count * sizeof(float), r.bg));
    void* output = rs ? (void*)r.local : (void*)r.base;
    CUDA(cudaMemsetAsync(output, 0, rs ? Shard : n * Shard, r.bg));
    auto input = rs ? (void*)r.base : (void*)r.local;
    prepare<<<512, 256, 0, r.bg>>>((__nv_bfloat16*)input, rs ? n * Shard / 2 : Shard / 2, r.hooks.rank, r.x);
    CUDA(cudaGetLastError());
  }
  sync(team);
  auto& root = team[0];
  Mode mode = root.hooks.mode;
  // Queue both independent streams before releasing the last rank's ready bit.
  for (auto& r : team) {
    CUDA(cudaSetDevice(r.hooks.rank));
    CUDA(cudaGraphLaunch(r.first, r.bg));
    if (!r.hooks.rank) {
      CUDA(cudaGraphLaunch(r.signal, r.fg));
      if (yields(mode)) CUDA(cudaGraphLaunch(r.resume, r.bg));
    }
  }
  sync(team);
  for (auto& r : team) {
    CUDA(cudaSetDevice(r.hooks.rank));
    void* out = rs ? (void*)r.local : (void*)r.base;
    verify<<<512, 256, 0, r.bg>>>((__nv_bfloat16*)out, rs ? Shard / 2 : n * Shard / 2,
                                 r.hooks.rank, n, rs, mode, r.y, r.log);
    CUDA(cudaGetLastError());
  }
  sync(team);
  Log main{};
  Tick longest = 0;
  Tick first = ~0ull, last = 0;
  for (auto& r : team) {
    int i = r.hooks.rank;
    CUDA(cudaSetDevice(i));
    Log log{};
    Requests req{};
    Signals signals{};
    Cursor saved[Blocks];
    CUDA(cudaMemcpy(&log, r.log, sizeof(log), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&req, r.requests, sizeof(req), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&signals, r.hooks.signals, sizeof(signals), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(saved, r.cursors, sizeof(saved), cudaMemcpyDeviceToHost));
    REQUIRE(!req.local && !req.global && !signals.mask && !log.errors);
    r.result = log;
    if (!i) main = log;
    Tick start = ~0ull, finish = 0;
    for (int b = 0; b < Blocks; ++b) {
      auto t = log.cta[b];
      REQUIRE(t.started && t.done > t.started);
      start = std::min(start, t.started);
      finish = std::max(finish, t.done);
      REQUIRE(t.done && t.total == r.task(rs).rounds(b, Blocks) && saved[b].next == t.total && !saved[b].published);
      REQUIRE(t.launches == 1u + (!i && yields(mode)));
      if (i && mode != Global) {
        REQUIRE(!t.seen && !t.stopped && !t.resumed);
        continue;
      }
      REQUIRE(t.seen && t.seen <= t.stopped && t.stopped <= t.resumed && t.resumed <= t.done);
      REQUIRE(t.checkpoint && t.checkpoint < t.total && t.restart == t.checkpoint);
      if (!i) {
        REQUIRE(log.sent && log.sent <= t.seen && t.stopped <= log.begin && log.begin <= log.end && log.end <= t.resumed);
        first = std::min(first, t.seen);
        last = std::max(last, t.stopped);
      }
    }
    longest = std::max(longest, finish - start);
  }
  if (yields(mode)) REQUIRE(last <= main.retired && main.retired <= main.begin);
  if (sample >= 0) {
    for (auto& r : team) {
      for (int b = 0; b < Blocks; ++b) {
        auto t = r.result.cta[b];
        std::fprintf(traceFile, "%s,%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%u\n",
                     rs ? "rs" : "ag", sample, r.hooks.rank, b, t.seen, t.stopped, t.resumed, t.done,
                     (Tick)t.checkpoint, (Tick)t.restart, (Tick)t.total, t.launches);
      }
    }
    REQUIRE(!std::fflush(traceFile));
    std::printf("%s,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", rs ? "rs" : "ag", sample, first - main.sent,
                last - first, yields(mode) ? main.retired - first : 0, main.end - main.begin,
                (Tick)main.cta[0].checkpoint, (Tick)main.cta[1].checkpoint,
                (yields(mode) ? main.retired : main.begin) - main.sent, longest);
    std::fflush(stdout);
  }
}
}  // namespace experiment

int main(int argc, char** argv) {
  using namespace experiment;
  REQUIRE(argc == 6);
  int id = std::atoi(argv[1]), n = std::atoi(argv[2]), repeats = std::atoi(argv[3]), delay = std::atoi(argv[4]);
  REQUIRE(id >= 0 && id <= 3 && n >= 2 && n <= 8 && repeats > 0 && delay > 0);
  Mode mode = Mode(id);
  std::vector<Rank> team(n);
  FILE* traceFile = std::fopen(argv[5], "wx");
  REQUIRE(traceFile);
  std::fputs("op,sample,rank,cta,seen_ns,stopped_ns,resumed_ns,done_ns,next,restart,total,launches\n", traceFile);
  setup(team, mode);
  std::puts("op,sample,signal_to_seen_ns,seen_to_saved_ns,seen_to_successor_ns,foreground_window_ns,cta0_next,cta1_next,signal_to_complete_ns,max_rank_span_ns");
  for (bool rs : {false, true}) {
    for (auto& r : team) {
      CUDA(cudaSetDevice(r.hooks.rank));
      build(r, rs, delay);
      CUDA(cudaGraphUpload(r.first, r.bg));
      if (!r.hooks.rank) {
        CUDA(cudaGraphUpload(r.signal, r.fg));
        if (yields(mode)) CUDA(cudaGraphUpload(r.resume, r.bg));
      }
    }
    sync(team);
    for (int sample = -1; sample < repeats; ++sample) run(team, rs, sample, traceFile);
    for (auto& r : team) {
      CUDA(cudaSetDevice(r.hooks.rank));
      CUDA(cudaGraphExecDestroy(r.first));
      if (!r.hooks.rank) {
        CUDA(cudaGraphExecDestroy(r.signal));
        if (yields(mode)) CUDA(cudaGraphExecDestroy(r.resume));
      }
    }
  }
  for (auto& r : team) {
    CUDA(cudaSetDevice(r.hooks.rank));
    if (!r.hooks.rank && mode == Gemm) BLAS(cublasDestroy(r.blas));
    NCCL(ncclDevCommDestroy(r.comm, &r.dev));
    NCCL(ncclCommWindowDeregister(r.comm, r.window));
    NCCL(ncclMemFree(r.base));
    CUDA(cudaFree(r.local));
    CUDA(cudaFree(r.requests));
    CUDA(cudaFree(r.cursors));
    CUDA(cudaFree(r.log));
    CUDA(cudaFree(r.x));
    CUDA(cudaStreamDestroy(r.bg));
    CUDA(cudaStreamDestroy(r.fg));
  }
  REQUIRE(!std::fclose(traceFile));
  for (auto& r : team) NCCL(ncclCommDestroy(r.comm));
}
