/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include "multimem_launch.h"
#include "multimem_control.h"
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void fail(const char* msg, int line) {
  std::fprintf(stderr, "persistent search line %d: %s\n", line, msg);
  std::exit(EXIT_FAILURE);
}
#define REQUIRE(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (0)
#define CUDA_OK(expr) do { cudaError_t err_ = (expr); if (err_) fail(cudaGetErrorString(err_), __LINE__); } while (0)
#define NCCL_OK(expr) do { ncclResult_t err_ = (expr); if (err_) fail(ncclGetErrorString(err_), __LINE__); } while (0)

static void checkLaunchAttributes() {
  unsigned cases = 0;
  for (int cc : {90, 100}) {
    for (int driver : {12000, 12030, 13000}) {
      for (unsigned flags = 0; flags < 64; ++flags) {
        const int domain = flags & 1;
        const bool spread = flags & 2, pdl = flags & 4, qos = flags & 8, eager = flags & 16;
        const int nvlink = (flags >> 5) & 1;
        const int blocks = cc == 100 ? 12 : 4;
        const MultimemLaunchPolicy policy{cc, nvlink, qos, MultimemPlanKind::Generic};
        MultimemLaunchAttrs list;
        list.configure(blocks, driver, policy, domain, spread, pdl);
        cudaEvent_t event = reinterpret_cast<cudaEvent_t>(&cases);
        if (eager && driver >= 12030) list.appendLaunchEvent(event);
        REQUIRE(list.count <= sizeof(list.attrs) / sizeof(list.attrs[0]));
        unsigned i = 0;
        const auto& dim = list.attrs[i++];
        REQUIRE(dim.id == cudaLaunchAttributeClusterDimension);
        REQUIRE(dim.val.clusterDim.x == unsigned(blocks) && dim.val.clusterDim.y == 1 && dim.val.clusterDim.z == 1);
        if (spread) {
          const auto& attr = list.attrs[i++];
          REQUIRE(attr.id == cudaLaunchAttributeClusterSchedulingPolicyPreference);
          REQUIRE(attr.val.clusterSchedulingPolicyPreference == cudaClusterSchedulingPolicySpread);
        }
        const auto& memory = list.attrs[i++];
        REQUIRE(memory.id == cudaLaunchAttributeMemSyncDomain);
        REQUIRE(int(memory.val.memSyncDomain) == (qos ? 0 : domain));
        if (pdl && driver >= 12030) {
          const auto& attr = list.attrs[i++];
          REQUIRE(attr.id == cudaLaunchAttributeProgrammaticStreamSerialization);
          REQUIRE(attr.val.programmaticStreamSerializationAllowed == 1);
        }
#if CUDART_VERSION >= 13000
        if (cc >= 100 && driver >= 13000) {
          const auto& attr = list.attrs[i++];
          REQUIRE(attr.id == cudaLaunchAttributeNvlinkUtilCentricScheduling);
          REQUIRE(attr.val.nvlinkUtilCentricScheduling == unsigned(nvlink));
        }
#endif
        if (eager && driver >= 12030) {
          const auto& attr = list.attrs[i++];
          REQUIRE(attr.id == cudaLaunchAttributeLaunchCompletionEvent);
          REQUIRE(attr.val.launchCompletionEvent.event == event && attr.val.launchCompletionEvent.flags == 0);
        }
        REQUIRE(i == list.count);
        ++cases;
      }
    }
  }
  std::fprintf(stderr, "Persistent search launch attributes passed %u host cases\n", cases);
}

static __global__ void computeProbe(const volatile uint32_t* ready) {
  // The first word of entry zero is the launch flag. Check it on every replay.
  if (*ready != 1) asm volatile("trap;");
}

using Trace = ncclMultimemTrace_t;
struct Type { const char* name; ncclDataType_t id; size_t bytes; };
const Type types[] = {{"bf16", ncclBfloat16, 2}, {"f16", ncclFloat16, 2}, {"f32", ncclFloat32, 4},
                      {"f8e4m3", ncclFloat8e4m3, 1}, {"f8e5m2", ncclFloat8e5m2, 1}};
constexpr size_t Capacity = 384 * 1024;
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
  uint64_t* replica{};
  unsigned* refs{};
  ncclWindow_t bitmapWindow{};
};

static void checkForeground(std::vector<Rank>& ranks) {
  auto transition = [&](int rank, int enter, uint64_t expected) {
    auto& r = ranks[rank];
    CUDA_OK(cudaSetDevice(rank));
    NCCL_OK(ncclMultimemForeground(r.comm, r.replica, r.refs, enter, r.stream));
    CUDA_OK(cudaStreamSynchronize(r.stream));
    for (int i=0; i<(int)ranks.size(); ++i) {
      uint64_t observed;
      CUDA_OK(cudaSetDevice(i));
      CUDA_OK(cudaMemcpy(&observed,ranks[i].replica,sizeof(observed),cudaMemcpyDeviceToHost));
      REQUIRE(observed == expected);
    }
  };
  transition(0,1,1);
  transition(0,1,1);
  transition(1,1,3);
  transition(0,0,3);
  transition(0,0,2);
  transition(1,0,0);
}

static void pack(unsigned char* dst, ncclDataType_t type, float x) {
  switch (type) {
  case ncclFloat32: std::memcpy(dst, &x, 4); break;
  case ncclFloat16: { auto v = __float2half(x); std::memcpy(dst, &v, 2); break; }
  case ncclBfloat16: { auto v = __float2bfloat16(x); std::memcpy(dst, &v, 2); break; }
  case ncclFloat8e4m3: *dst = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); break;
  case ncclFloat8e5m2: *dst = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2); break;
  default: fail("unsupported type", __LINE__);
  }
}

static void writeRow(FILE* out, const Rank& r, const Trace& row, int rank, int cta, uint64_t id,
                     const ncclMultimemTask_t& task) {
  for (int i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) std::fputc('-', out);
    std::fprintf(out, "%02x", (unsigned char)r.uuid.bytes[i]);
  }
  const char* name = task.kind == ncclMultimemRS ? "ncclSymkRun_ReduceScatter_LDMC" : "ncclSymkRun_AllGather_STMC";
  std::fprintf(out, ",%" PRIu64 ",%d,%d,%u,%u,%s,%d,%d,%" PRIu64 ",%" PRIu64 "\n", id, rank, cta, row.ticket,
               row.sm, name, task.type, task.op, row.start, row.end);
}

static unsigned char agValue(int rank, size_t byte, uint64_t id) {
  return (unsigned char)(rank * 37 + byte * 17 + byte / 257 + id);
}
static float rsValue(int rank, size_t index, uint64_t id) {
  return 1 + ((index + index / 17 + rank * 3 + id) % 7 < 3);
}

static void run(std::vector<Rank>& ranks, const Type& ag, const Type& rs, ncclRedOp_t op,
                bool rsFirst, int ctas, uint64_t id, FILE* out) {
  const int n = ranks.size();
  const bool split = std::getenv("NCCL_MULTIMEM_SMOKE_SPLIT") != nullptr;
  const char* layout = std::getenv("NCCL_MULTIMEM_SMOKE_AG_WARPS");
  unsigned aw = layout ? std::atoi(layout) : 0;
  const char* rsLayout = std::getenv("NCCL_MULTIMEM_SMOKE_RS_WARPS");
  unsigned rw = rsLayout ? std::atoi(rsLayout) : 16 - aw;
  REQUIRE(!layout || (split && aw > 0 && aw < 16 && rw > 0 && rw < 16 && (aw + rw == 8 || aw + rw == 16)));
  const bool chain = std::getenv("NCCL_MULTIMEM_SMOKE_CHAIN") != nullptr;
  const char* homogeneous = std::getenv("NCCL_MULTIMEM_SMOKE_BF16");
  const bool agOnly = homogeneous && !std::strcmp(homogeneous, "ag");
  const bool rsOnly = homogeneous && !std::strcmp(homogeneous, "rs");
  if (homogeneous) {
    REQUIRE(std::getenv("NCCL_MULTIMEM_SMOKE_GRAPH") && !chain && !split && rsFirst);
    REQUIRE(ag.id == ncclBfloat16 && rs.id == ncclBfloat16);
    REQUIRE(agOnly || (rsOnly && (op == ncclSum || op == ncclAvg)));
  }
  if (chain) REQUIRE(!split && rsFirst && ag.id == ncclBfloat16 && rs.id == ncclBfloat16 && op == ncclAvg);
  // Four separate buffers per operation. The fixed second RS and AG exercise
  // a change of type and reduction inside one already running kernel.
  const size_t off = id % 2 ? 4 : 0;
  const size_t a = 256 * 1024 + (off ? 12 : 0), b = 320 * 1024 + (off ? 4 : 0);
  const size_t small = 5248;
  std::vector<unsigned char> input(n * Capacity), actual(n * Capacity), expected(n * Capacity);
  std::vector<std::vector<ncclMultimemTask_t>> tasks(n);
  for (int rank = 0; rank < n; ++rank) {
    auto& r = ranks[rank];
    CUDA_OK(cudaSetDevice(rank));
    for (size_t i = 0; i < a + small; ++i) input[i] = agValue(rank, i, id);
    CUDA_OK(cudaMemcpy(r.agSend + off, input.data(), a + small, cudaMemcpyHostToDevice));
    for (size_t i = 0; i < n * b / rs.bytes; ++i) pack(&input[i * rs.bytes], rs.id, rsValue(rank, i, id));
    for (size_t i = 0; i < n * small / 2; ++i) pack(&input[n * b + i * 2], ncclBfloat16, rank + 1);
    CUDA_OK(cudaMemcpy(r.rsSend + off, input.data(), n * (b + small), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemsetAsync(r.rsRecv, 0, Capacity, r.stream));
    CUDA_OK(cudaMemsetAsync(r.agRecv, 0, n * Capacity, r.stream));
    tasks[rank] = {
      {r.rsSend + off, r.rsRecv + off, b / rs.bytes, rs.id, op, ncclMultimemRS},
      {r.rsSend + off + n * b, r.rsRecv + off + b, small / 2, ncclBfloat16, ncclMax, ncclMultimemRS},
      {r.agSend + off, r.agRecv + off, a / ag.bytes, ag.id, ncclSum, ncclMultimemAG},
      {r.agSend + off + a, r.agRecv + off + n * a, small / 2, ncclBfloat16, ncclSum, ncclMultimemAG}
    };
    if (chain) {
      // RS -> AG -> RS -> AG. Reuse both outputs so stale data cannot pass:
      // the first pair averages, the second sums. Each rank owns a distinct shard.
      auto reduce = tasks[rank][0];
      ncclMultimemTask_t gather{r.rsRecv + off, r.agRecv + off, b / 2, ncclBfloat16, ncclSum, ncclMultimemAG};
      tasks[rank] = {reduce, gather,
                     {r.agRecv + off, r.rsRecv + off, b / 2, ncclBfloat16, ncclSum, ncclMultimemRS}, gather};
    }
    auto bad = tasks[rank][0];
    if (rsOnly) tasks[rank][1].op = op;
    bad.op = ncclProd;
    REQUIRE(ncclMultimemCheck(r.comm, &bad) == ncclInvalidArgument);
    if (!rsFirst) std::rotate(tasks[rank].begin(), tasks[rank].begin()+2, tasks[rank].end());
    for (const auto& t : tasks[rank]) NCCL_OK(ncclMultimemCheck(r.comm, &t));
  }
  auto verify = [&]() {
    for (int rank = 0; rank < n; ++rank) {
      auto& r = ranks[rank];
      CUDA_OK(cudaSetDevice(rank));
      CUDA_OK(cudaStreamSynchronize(r.stream));
      CUDA_OK(cudaStreamSynchronize(r.compute));
      CUDA_OK(cudaMemcpy(actual.data(), r.agRecv, n * Capacity, cudaMemcpyDeviceToHost));
      std::fill(expected.begin(), expected.end(), 0);
      if (chain) {
        for (size_t i = 0; i < n * b / 2; ++i) {
          float sum = 0;
          for (int peer = 0; peer < n; ++peer) sum += rsValue(peer, i, id);
          pack(&expected[off + i * 2], ncclBfloat16, sum);
        }
        REQUIRE(actual == expected);
        CUDA_OK(cudaMemcpy(actual.data(), r.rsRecv, Capacity, cudaMemcpyDeviceToHost));
        REQUIRE(std::memcmp(actual.data() + off, expected.data() + off + rank * b, b) == 0);
        continue;
      }
      if (!rsOnly) {
        for (size_t i = 0; i < n * a; ++i) expected[off + i] = agValue(i / a, i % a, id);
        for (size_t i = 0; i < n * small; ++i) expected[off + n * a + i] = agValue(i / small, a + i % small, id);
      }
      REQUIRE(actual == expected);
      CUDA_OK(cudaMemcpy(actual.data(), r.rsRecv, Capacity, cudaMemcpyDeviceToHost));
      std::fill(expected.begin(), expected.end(), 0);
      if (agOnly) {
        REQUIRE(std::memcmp(actual.data(), expected.data(), Capacity) == 0);
        continue;
      }
      for (size_t i = 0; i < b / rs.bytes; ++i) {
        float x = 0;
        for (int peer = 0; peer < n; ++peer) {
          float v = rsValue(peer, rank * (b / rs.bytes) + i, id);
          if (op == ncclMax) x = std::max(x, v);
          else if (op == ncclMin) x = peer ? std::min(x, v) : v;
          else x += v;
        }
        pack(&expected[off + i * rs.bytes], rs.id, op == ncclAvg ? x / n : x);
      }
      float smallResult = rsOnly ? (n + 1) * 0.5f * (op == ncclAvg ? 1 : n) : n;
      for (size_t i = 0; i < small; i += 2) pack(&expected[off + b + i], ncclBfloat16, smallResult);
      REQUIRE(std::memcmp(actual.data(), expected.data(), Capacity) == 0);
    }
  };
  if (std::getenv("NCCL_MULTIMEM_SMOKE_GRAPH")) {
    REQUIRE(!out && (!split || (rsFirst && ctas <= 6)));
    // Every search trial must exercise the launch-first Plan used by FSDP.
    const unsigned taskCount = homogeneous ? 2 : 4;
    size_t bytes = taskCount * ncclMultimemPlanEntrySize();
    std::vector<void*> device(n);
    std::vector<SearchControl*> controls(n);
    std::vector<SearchRegion*> regions(n);
    std::vector<cudaGraphExec_t> execs(n);
    for (int i = 0; i < n; ++i) {
      auto& r = ranks[i];
      CUDA_OK(cudaSetDevice(i));
      CUDA_OK(cudaStreamSynchronize(r.stream));
      ncclMultimemPlanTask_t batch[4]{};
      for (unsigned t = 0; t < taskCount; ++t) {
        unsigned policy = (t + (id & 1) * 2) % taskCount;
        batch[t] = {tasks[i][t + (agOnly ? 2 : 0)], (policy & 1) ? 64u : 0u, policy >> 1};
      }
      const auto* dev = n == 2 ? &r.dev : nullptr;
      void* host = nullptr;
      CUDA_OK(cudaMallocHost(&host, bytes));
      CUDA_OK(cudaMalloc(&device[i], bytes));
      CUDA_OK(cudaMalloc(&controls[i], taskCount*sizeof(SearchControl)));
      CUDA_OK(cudaMalloc(&regions[i], sizeof(SearchRegion)));
      cudaGraph_t graph;
      cudaGraphNode_t waitNode = nullptr;
      CUDA_OK(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal));
      {
        NCCL_OK(ncclMultimemPlanRecordFirst(r.comm, dev, ctas, split ? 2 : 0, batch, taskCount,
                   host, device[i], bytes, r.stream, aw, aw ? rw : 0, r.launched));
        CUDA_OK(cudaStreamWaitEvent(r.compute, r.launched));
        // Match PyTorch 2.13's allocator query before the first compute launch.
        cudaStreamCaptureStatus status{};
        unsigned long long captureId = 0;
        cudaGraph_t captureGraph{};
        const cudaGraphNode_t* deps = nullptr;
        size_t count = 0;
#if CUDART_VERSION >= 13000
        CUDA_OK(cudaStreamGetCaptureInfo(r.compute, &status, &captureId, &captureGraph, &deps, nullptr, &count));
#else
        CUDA_OK(cudaStreamGetCaptureInfo_v2(r.compute, &status, &captureId, &captureGraph, &deps, &count));
#endif
        REQUIRE(status == cudaStreamCaptureStatusActive && count == 1);
        waitNode = deps[0];
        computeProbe<<<1, 1, 0, r.compute>>>(static_cast<const uint32_t*>(device[i]));
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaEventRecord(r.launched, r.compute));
        CUDA_OK(cudaStreamWaitEvent(r.stream, r.launched));
      }
      CUDA_OK(cudaStreamEndCapture(r.stream, &graph));
      CUDA_OK(cudaMemcpyAsync(device[i], host, bytes, cudaMemcpyHostToDevice, r.stream));
      CUDA_OK(cudaStreamSynchronize(r.stream));
      CUDA_OK(cudaFreeHost(host));
      size_t nodes = 0;
      CUDA_OK(cudaGraphGetNodes(graph, nullptr, &nodes));
      REQUIRE(nodes == 4);
      cudaGraphNode_t node;
      size_t roots = 1;
      CUDA_OK(cudaGraphGetRootNodes(graph, &node, &roots));
      REQUIRE(roots == 1);
      {
        // reset -> {communication, wait}, wait -> compute. No edge from
        // communication completion to compute and no annotated launch edges.
        cudaGraphNode_t from[3]{}, to[3]{}, reset = node;
        cudaGraphEdgeData edge[3]{};
        size_t edges = 3;
#if CUDART_VERSION >= 13000
        CUDA_OK(cudaGraphGetEdges(graph, from, to, edge, &edges));
#else
        CUDA_OK(cudaGraphGetEdges_v2(graph, from, to, edge, &edges));
#endif
        REQUIRE(edges == 3);
        cudaGraphNodeType rootType;
        CUDA_OK(cudaGraphNodeGetType(reset, &rootType));
        REQUIRE(rootType == cudaGraphNodeTypeMemset);
        bool fork = false, probe = false;
        node = nullptr;
        for (int j = 0; j < 3; ++j) {
          REQUIRE(!edge[j].type && !edge[j].from_port && !edge[j].to_port);
          if (from[j] == reset && to[j] == waitNode) fork = true;
          else if (from[j] == reset) node = to[j];
          else if (from[j] == waitNode) probe = true;
        }
        REQUIRE(fork && probe && node);
      }
      // libnccl and the executable can have separate static CUDA runtimes.
      // Inspect the CUfunction directly without resolving a local host stub.
      void* symbol = nullptr;
      CUDA_OK(cudaGetDriverEntryPointByVersion("cuGraphKernelNodeGetParams", &symbol, 12000, cudaEnableDefault));
      auto getParams = reinterpret_cast<PFN_cuGraphKernelNodeGetParams_v12000>(symbol);
      CUDA_KERNEL_NODE_PARAMS_v2 params{};
      REQUIRE(getParams && getParams(reinterpret_cast<CUgraphNode>(node), &params) == CUDA_SUCCESS);
      REQUIRE(params.sharedMemBytes == 0);
      REQUIRE(params.blockDimX == (aw ? 32 * (aw + rw) : 512) && params.blockDimY == 1 && params.blockDimZ == 1);
      REQUIRE(params.gridDimX == (split && !aw ? 2u : 1u) * ctas);
      // Inspect the captured communication node, not the replay stream.
      cudaKernelNodeAttrValue value{};
      CUDA_OK(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeMemSyncDomain, &value));
      const char* domain = std::getenv("NCCL_MEM_SYNC_DOMAIN");
      const int expectedDomain = homogeneous ? (domain ? std::atoi(domain) : 1) : 0;
      REQUIRE(int(value.memSyncDomain) == expectedDomain);
      CUDA_OK(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeClusterDimension, &value));
      REQUIRE(value.clusterDim.x == params.gridDimX && value.clusterDim.y == 1 && value.clusterDim.z == 1);
      const char* spread = std::getenv("NCCL_MULTIMEM_CLUSTER_SPREAD");
      if (!spread || std::atoi(spread)) {
        CUDA_OK(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeClusterSchedulingPolicyPreference, &value));
        REQUIRE(value.clusterSchedulingPolicyPreference == cudaClusterSchedulingPolicySpread);
      }
      cudaKernelNodeAttrValue mapping{};
      CUDA_OK(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeMemSyncDomainMap, &mapping));
      std::fprintf(stderr, "Plan domain=%d physical=%d grid=%u threads=%u\n", expectedDomain,
                   expectedDomain ? mapping.memSyncDomainMap.remote : mapping.memSyncDomainMap.default_,
                   params.gridDimX, params.blockDimX);
      CUDA_OK(cudaGraphInstantiate(&execs[i], graph, 0));
      CUDA_OK(cudaGraphDestroy(graph));
      NCCL_OK(ncclMultimemPlanSetControls(device[i], bytes, controls[i], taskCount, r.stream));
    }
    for (int replay = 0; replay < (chain ? 16 : 3); ++replay) {
      // Exercise changing rates and restoring zero on the same executable.
      // Finish every host copy before submitting any peer-dependent grid.
      for (int i = 0; i < n; ++i) {
        CUDA_OK(cudaSetDevice(i));
        uint32_t* cycles = nullptr;
        SearchRegion region{10000, replay % 3 == 1 ? uint64_t(1)<<32 : 0, 65536*1024, 2};
        CUDA_OK(cudaMemcpy(regions[i], &region, sizeof(region), cudaMemcpyHostToDevice));
        SearchControl rows[4]{};
        for (unsigned t=0; t<taskCount; ++t) {
          rows[t].count = replay%3 == 2 ? 0 : 1;
          rows[t].regions = regions[i];
          rows[t].shardBytes = 4096;
          if (replay%3 == 2) rows[t].fastCycles = 1ull<<32;
        }
        CUDA_OK(cudaMemcpy(controls[i],rows,taskCount*sizeof(SearchControl),cudaMemcpyHostToDevice));
        CUDA_OK(cudaMallocHost(&cycles, taskCount * sizeof(uint32_t)));
        for (unsigned t = 0; t < taskCount; ++t) cycles[t] = replay % 3 == 1 ? 128 * (t + 1) : 0;
        std::vector<unsigned char> before(bytes), after(bytes);
        CUDA_OK(cudaMemcpy(before.data(), device[i], bytes, cudaMemcpyDeviceToHost));
        REQUIRE(ncclMultimemPlanSetPauses(device[i], bytes - 1, cycles, taskCount, ranks[i].stream)
                == ncclInvalidArgument);
        NCCL_OK(ncclMultimemPlanSetPauses(device[i], bytes, cycles, taskCount, ranks[i].stream));
        CUDA_OK(cudaStreamSynchronize(ranks[i].stream));
        CUDA_OK(cudaMemcpy(after.data(), device[i], bytes, cudaMemcpyDeviceToHost));
        if (replay % 3) {
          const size_t pitch = ncclMultimemPlanEntrySize();
          for (unsigned t = 0; t < taskCount; ++t) {
            unsigned changed = 0;
            for (size_t j = 0; j < pitch; j += sizeof(uint32_t)) {
              size_t offset = pitch * t + j;
              if (!std::memcmp(&before[offset], &after[offset], sizeof(uint32_t))) continue;
              REQUIRE(!std::memcmp(&after[offset], &cycles[t], sizeof(uint32_t)));
              ++changed;
            }
            REQUIRE(changed == 1);
          }
        }
        CUDA_OK(cudaFreeHost(cycles));
      }
      for (int i = 0; i < n; ++i) {
        CUDA_OK(cudaSetDevice(i));
        auto& r = ranks[i];
        CUDA_OK(cudaMemsetAsync(r.rsRecv, 0, Capacity, r.stream));
        CUDA_OK(cudaMemsetAsync(r.agRecv, 0, n * Capacity, r.stream));
        CUDA_OK(cudaGraphLaunch(execs[i], r.stream));
      }
      verify();
      for (int i=0; i<n; ++i) {
        CUDA_OK(cudaSetDevice(i));
        SearchControl rows[4]{};
        CUDA_OK(cudaMemcpy(rows,controls[i],taskCount*sizeof(SearchControl),cudaMemcpyDeviceToHost));
        for (unsigned t=0; t<taskCount; ++t) REQUIRE(rows[t].startNs && rows[t].endNs > rows[t].startNs);
      }
    }
    for (int i = 0; i < n; ++i) {
      CUDA_OK(cudaSetDevice(i));
      CUDA_OK(cudaGraphExecDestroy(execs[i]));
      CUDA_OK(cudaFree(controls[i]));
      CUDA_OK(cudaFree(regions[i]));
      CUDA_OK(cudaFree(device[i]));
    }
    return;
  }
  if (split) {
    REQUIRE(rsFirst && ctas <= 6 && !out);
    for (int mode = 0; mode < 4; ++mode) {
      for (int i = 0; i < n; ++i) {
        auto& r = ranks[i];
        CUDA_OK(cudaSetDevice(i));
        CUDA_OK(cudaMemsetAsync(r.rsRecv, 0, Capacity, r.stream));
        CUDA_OK(cudaMemsetAsync(r.agRecv, 0, n * Capacity, r.stream));
        if (aw) {
          NCCL_OK(ncclMultimemStartWarp(r.queue, 4, r.comm, n == 2 ? &r.dev : nullptr,
                                        ctas, r.stream, r.launched, 2, mode & 1 ? 64 : 0,
                                        mode & 1 ? 128 : 0, mode & 2 ? 3 : 0, aw, rw));
        } else {
          NCCL_OK(ncclMultimemStartEx(r.queue, 4, r.comm, n == 2 ? &r.dev : nullptr,
                                    ctas, r.stream, r.launched, 2, mode & 1 ? 64 : 0,
                                    mode & 1 ? 128 : 0, mode & 2 ? 3 : 0));
        }
        for (int j = 0; j < 4; ++j) {
          uint32_t ticket;
          NCCL_OK(ncclMultimemSubmit(r.queue, &tasks[i][j], &ticket));
          REQUIRE(ticket == j + 1u);
        }
        NCCL_OK(ncclMultimemStop(r.queue));
        NCCL_OK(ncclMultimemWait(r.queue, 4, r.compute));
      }
      for (int i = 0; i < n; ++i) {
        auto& r = ranks[i];
        CUDA_OK(cudaSetDevice(i));
        CUDA_OK(cudaStreamSynchronize(r.compute));
        CUDA_OK(cudaStreamSynchronize(r.stream));
        uint32_t done;
        NCCL_OK(ncclMultimemQuery(r.queue, &done));
        REQUIRE(done == 4);
        for (int c = 0; c < ctas; ++c) {
          Trace left{}, right{};
          NCCL_OK(ncclMultimemTrace(r.queue, 1, c, &left));
          NCCL_OK(ncclMultimemTrace(r.queue, 3, c, &right));
          if (aw) REQUIRE(left.sm == right.sm);
          REQUIRE(left.start < left.end && right.start < right.end);
        }
      }
    }
  } else {
  for (int i = 0; i < n; ++i) {
    auto& r = ranks[i];
    CUDA_OK(cudaSetDevice(i));
    NCCL_OK(ncclMultimemStart(r.queue, 2, r.comm, n == 2 ? &r.dev : nullptr, ctas, r.stream, r.launched));
  }
  // Fill the ring, observe device progress with stop still clear, and reuse both slots.
  for (int pair = 0; pair < 2; ++pair) {
    for (int t = 2 * pair; t < 2 * pair + 2; ++t) {
      for (int rank = 0; rank < n; ++rank) {
        auto& r = ranks[rank];
        CUDA_OK(cudaSetDevice(rank));
        uint32_t ticket;
        NCCL_OK(ncclMultimemSubmit(r.queue, &tasks[rank][t], &ticket));
        REQUIRE(ticket == t + 1u);
        if (tasks[rank][t].kind == ncclMultimemRS) NCCL_OK(ncclMultimemWait(r.queue, ticket, r.compute));
      }
    }
    if (pair == 1) {
      for (auto& r : ranks) {
        NCCL_OK(ncclMultimemStop(r.queue));
        uint32_t ticket;
        REQUIRE(ncclMultimemSubmit(r.queue, &tasks[0][0], &ticket) == ncclInvalidUsage);
      }
    }
    for (int rank = 0; rank < n; ++rank) {
      auto& r = ranks[rank];
      CUDA_OK(cudaSetDevice(rank));
      uint32_t completed = 0;
      do { NCCL_OK(ncclMultimemQuery(r.queue, &completed)); } while (completed < 2 * pair + 2u);
      REQUIRE(completed == 2 * pair + 2u);
      if (pair == 0) REQUIRE(cudaStreamQuery(r.stream) == cudaErrorNotReady);
      for (int t = 2 * pair; t < 2 * pair + 2; ++t) {
        for (int cta = 0; cta < ctas; ++cta) {
          Trace row{};
          NCCL_OK(ncclMultimemTrace(r.queue, t + 1, cta, &row));
          REQUIRE(row.ticket == t + 1u && row.start < row.end);
          if (out) writeRow(out, r, row, rank, cta, id, tasks[rank][t]);
        }
      }
    }
  }
  }
  verify();
}

int main(int argc, char** argv) {
  checkLaunchAttributes();
  if (argc == 2 && !std::strcmp(argv[1], "--host-only")) {
    int version = 0;
    NCCL_OK(ncclGetVersion(&version));
    REQUIRE(version == 23203);
    REQUIRE(ncclMultimemPlanEntrySize() > 0);
    REQUIRE(std::strcmp(ncclMultimemPlanSearchVersion(), "search-v2" NCCL_SUFFIX) == 0);
    REQUIRE(ncclMultimemPlanSetControls(nullptr, 0, nullptr, 0, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemForeground(nullptr, nullptr, nullptr, 0, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemSegmentOffset() > 0);
    REQUIRE(ncclMultimemPlanSetPauses(nullptr, 0, nullptr, 0, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemPlanRecord(nullptr, nullptr, 0, 0, nullptr, 0, nullptr, nullptr, 0, nullptr)
            == ncclInvalidArgument);
    REQUIRE(ncclMultimemPlanCreate(nullptr, nullptr, nullptr, 0, 0, nullptr, 0) == ncclInvalidArgument);
    REQUIRE(ncclMultimemPlanLaunch(nullptr, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemPlanDestroy(nullptr) == ncclInvalidArgument);
    REQUIRE(!ncclMultimemQueueSize(0) && ncclMultimemQueueSize(2) > ncclMultimemQueueSize(1));
    REQUIRE(ncclMultimemStart(nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemQosAddress(nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemStartEx(nullptr, 2, nullptr, nullptr, 4, nullptr, nullptr, 1, 32, 32, 3) == ncclInvalidArgument);
    REQUIRE(ncclMultimemCheck(nullptr, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemSubmit(nullptr, nullptr, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemWait(nullptr, 0, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemStop(nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemTrace(nullptr, 0, 0, nullptr) == ncclInvalidArgument);
    REQUIRE(ncclMultimemQuery(nullptr, nullptr) == ncclInvalidArgument);
    std::puts("Persistent search ABI and null-argument guards passed (host only)");
    return 0;
  }
  REQUIRE(argc >= 2 && argc % 2 == 0);
  const int n = std::atoi(argv[1]);
  REQUIRE(n == 2 || n == 4);
  const char *agArg = nullptr, *rsArg = nullptr, *opArg = nullptr, *orderArg = "rs-ag", *csv = nullptr;
  int ctasArg = 0;
  for (int i = 2; i < argc; i += 2) {
    const char* key = argv[i];
    const char* value = argv[i + 1];
    if (!std::strcmp(key, "--ag-type")) agArg = value;
    else if (!std::strcmp(key, "--rs-type")) rsArg = value;
    else if (!std::strcmp(key, "--order")) orderArg = value;
    else if (!std::strcmp(key, "--op")) opArg = value;
    else if (!std::strcmp(key, "--ctas")) {
      ctasArg = std::atoi(value);
      REQUIRE(ctasArg == 1 || ctasArg == 2 || ctasArg == 4 || ctasArg == 6 || ctasArg == 8);
    } else if (!std::strcmp(key, "--trace-csv")) csv = value;
    else fail("unknown argument", __LINE__);
  }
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
    CUDA_OK(cudaHostAlloc(&r.queue, ncclMultimemQueueSize(4), cudaHostAllocMapped));
    NCCL_OK(ncclMemAlloc((void**)&r.agRecv, n * Capacity));
    NCCL_OK(ncclMemAlloc((void**)&r.rsSend, n * Capacity));
    NCCL_OK(ncclMemAlloc((void**)&r.replica, sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&r.refs,sizeof(unsigned)));
    CUDA_OK(cudaMemsetAsync(r.replica,0,sizeof(uint64_t),r.stream));
    CUDA_OK(cudaMemsetAsync(r.refs,0,sizeof(unsigned),r.stream));
    CUDA_OK(cudaStreamSynchronize(r.stream));
  }
  NCCL_OK(ncclGroupStart());
  for (int i = 0; i < n; ++i) {
    auto& r = ranks[i];
    CUDA_OK(cudaSetDevice(i));
    NCCL_OK(ncclCommWindowRegister(comms[i], r.agRecv, n * Capacity, &r.agWindow, NCCL_WIN_COLL_SYMMETRIC));
    NCCL_OK(ncclCommWindowRegister(comms[i], r.rsSend, n * Capacity, &r.rsWindow, NCCL_WIN_COLL_SYMMETRIC));
    NCCL_OK(ncclCommWindowRegister(comms[i], r.replica,sizeof(uint64_t),&r.bitmapWindow,NCCL_WIN_COLL_SYMMETRIC));
  }
  NCCL_OK(ncclGroupEnd());
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaMultimem = true;
  // Exercise serial launches with exactly the native per-channel slots.
  reqs.lsaBarrierCount = std::getenv("NCCL_MULTIMEM_SMOKE_SPLIT") ? 2 * (ctasArg ? ctasArg : 6) + 1 : (ctasArg ? ctasArg : MaxCtas);
  NCCL_OK(ncclGroupStart());
  for (int i = 0; i < n; ++i) {
    CUDA_OK(cudaSetDevice(i));
    NCCL_OK(ncclDevCommCreate(comms[i], &reqs, &ranks[i].dev));
  }
  NCCL_OK(ncclGroupEnd());
  if (std::getenv("NCCL_MULTIMEM_SMOKE_GRAPH")) checkForeground(ranks);
  FILE* out = nullptr;
  if (csv) {
    out = std::fopen(csv, "wx");
    REQUIRE(out);
    std::fputs("gpu_uuid,launch_id,rank,cta,ticket,sm,name,dtype,op,start,end\n", out);
  }
  uint64_t id = 0;
  for (bool rsFirst : {true, false}) {
    if (std::strcmp(orderArg, "both") && std::strcmp(orderArg, rsFirst ? "rs-ag" : "ag-rs"))
      continue;
    for (int ctas : {1, 2, 4, 6, 8}) {
      if (std::getenv("NCCL_MULTIMEM_SMOKE_SPLIT") && ctas > 6) continue;
      if (std::getenv("NCCL_MULTIMEM_SMOKE_AG_WARPS") && ctas > 4) continue;
      if (ctasArg && ctas != ctasArg) continue;
      for (auto op : {ncclSum, ncclAvg, ncclMin, ncclMax}) {
        const char* opName = op == ncclSum ? "sum" : op == ncclAvg ? "avg" : op == ncclMin ? "min" : "max";
        if (opArg && std::strcmp(opArg, opName)) continue;
        for (const auto& rs : types) {
#ifndef NCCL_PERSISTENT_FP8
          if (rs.bytes == 1) continue;
#endif
          if ((op == ncclMin || op == ncclMax) && rs.bytes != 2) continue;
          if (rsArg && std::strcmp(rsArg, rs.name)) continue;
          for (const auto& ag : types) {
            if (agArg ? std::strcmp(agArg, ag.name) != 0 : ag.id != ncclBfloat16) continue;
            for (int shape = 0; shape < 2; ++shape) run(ranks, ag, rs, op, rsFirst, ctas, id++, out);
            std::printf("PASS %s, %d CTAs, AG=%s RS=%s %s, aligned + tail\n",
                        rsFirst ? "rs-ag" : "ag-rs", ctas, ag.name, rs.name, opName);
          }
        }
      }
    }
  }
  REQUIRE(id != 0);
  if (out) REQUIRE(std::fclose(out) == 0);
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
    NCCL_OK(ncclCommWindowDeregister(comms[i],r.bitmapWindow));
    NCCL_OK(ncclMemFree(r.replica));
    CUDA_OK(cudaFree(r.refs));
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
