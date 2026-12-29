// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "pause.cuh"
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <vector>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(2); } } while (0)
#define CUDA(x) do { auto e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(3); } } while (0)
#define NCCL(x) do { auto e_ = (x); if (e_ != ncclSuccess) { std::fprintf(stderr, "NCCL %s: %s\n", #x, ncclGetErrorString(e_)); std::exit(4); } } while (0)

namespace {
enum Variant { Baseline, Armed, Stream, Tail };
const char* names[] = {"baseline", "armed", "stream", "tail"};
constexpr unsigned Ranks = 4;

struct Rank {
    ncclComm_t comm;
    ncclDevComm_t dev{};
    ncclWindow_t agWindow, rsWindow;
    Bf *agIn, *agOut, *rsIn, *rsOut;
    uint4 *agMc, *rsMc;
    unsigned* errors;
    Control* probe;
    unsigned* flag;
    cudaStream_t control;
    cudaStream_t stream;
    cudaEvent_t start, stop;
    std::vector<cudaGraphExec_t> graphs;
};

__device__ int value(size_t i, unsigned rank, unsigned seed) {
    // Integer BF16 sums stay exact for up to eight ranks.
    return 1 + ((i * 13 + (i >> 11) * 7 + (i >> 19) * 3 + rank * 5 + seed) % 23);
}

template<bool Verify>
__global__ void data(Bf* agIn, Bf* agOut, Bf* rsIn, Bf* rsOut, unsigned* errors,
                     unsigned rank, unsigned n, unsigned seed) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n * Elems; i += gridDim.x * blockDim.x) {
        if constexpr (!Verify) {
            rsIn[i] = __float2bfloat16(float(value(i, rank, seed + 7)));
            if (i < Elems) agIn[i] = __float2bfloat16(float(value(i, rank, seed)));
        } else {
            if (__bfloat162float(agOut[i]) != value(i % Elems, i / Elems, seed)) atomicAdd(errors, 1u);
            if (i < Elems) {
                int expected = 0;
                for (unsigned p = 0; p < n; ++p) expected += value(rank * Elems + i, p, seed + 7);
                if (__bfloat162float(rsOut[i]) != expected) atomicAdd(errors + 1, 1u);
            }
        }
    }
}

void capture(Rank& r, Variant variant) {
    const bool base = variant == Baseline;
    auto fn = variant == Armed ? controlled<false> : controlled<true>;
    auto original = syncPair<Loads, false, false>;
    auto agIn = reinterpret_cast<uint4*>(r.agIn);
    auto rsOut = reinterpret_cast<uint4*>(r.rsOut);
    CUDA(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal));
    if (base)
        original<<<Ctas, Threads, 0, r.stream>>>(r.dev, agIn, r.agMc, r.rsMc, rsOut, 1, nullptr);
    else
        fn<<<Ctas, Block, 0, r.stream>>>(r.dev, agIn, r.agMc, r.rsMc, rsOut, r.flag, r.probe);
    CUDA(cudaGetLastError());
    cudaGraph_t graph;
    CUDA(cudaStreamEndCapture(r.stream, &graph));
    size_t count = 0;
    CUDA(cudaGraphGetNodes(graph, nullptr, &count));
    CHECK(count == 1);
    cudaGraphNode_t node;
    CUDA(cudaGraphGetNodes(graph, &node, &count));
    cudaKernelNodeParams p{};
    CUDA(cudaGraphKernelNodeGetParams(node, &p));
    CHECK(p.func == (base ? reinterpret_cast<void*>(original) : reinterpret_cast<void*>(fn)));
    CHECK(p.gridDim.x == Ctas && p.gridDim.y == 1 && p.gridDim.z == 1);
    CHECK(p.blockDim.x == (base ? Threads : Block) && p.blockDim.y == 1 && p.blockDim.z == 1);
    cudaKernelNodeAttrValue attr{};
    attr.accessPolicyWindow = {r.flag, Window, 1.f, cudaAccessPropertyPersisting, cudaAccessPropertyNormal};
    CUDA(cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &attr));
    cudaKernelNodeAttrValue actual{};
    CUDA(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &actual));
    const auto& w = actual.accessPolicyWindow;
    CHECK(w.base_ptr == r.flag && w.num_bytes == Window && w.hitRatio == 1.f &&
          w.hitProp == cudaAccessPropertyPersisting);
    cudaGraphExec_t exec;
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    CUDA(cudaGraphDestroy(graph));
    r.graphs.push_back(exec);
}

void initialize(std::vector<Rank>& team) {
    const int n = team.size();
    int devices, version;
    CUDA(cudaGetDeviceCount(&devices));
    NCCL(ncclGetVersion(&version));
    static_assert(NCCL_VERSION_CODE == 23203);
    CHECK(devices >= n && version == NCCL_VERSION_CODE);
    std::vector<ncclComm_t> comms(n);
    NCCL(ncclCommInitAll(comms.data(), n, nullptr));
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        r.comm = comms[i];
        CUDA(cudaSetDevice(i));
        cudaDeviceProp prop;
        CUDA(cudaGetDeviceProperties(&prop, i));
        CHECK(devices == n && prop.major == 9 && std::strstr(prop.name, "H800"));
        std::printf("DEVICE_UUID %d ", i);
        for (unsigned char c : prop.uuid.bytes) std::printf("%02x", c);
        std::printf("\n");
        CUDA(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&r.start));
        CUDA(cudaEventCreate(&r.stop));
        CUDA(cudaMalloc(&r.agIn, Bytes));
        CUDA(cudaMalloc(&r.rsOut, Bytes));
        CUDA(cudaMalloc(&r.errors, 2 * sizeof(unsigned)));
        CHECK(prop.persistingL2CacheMaxSize >= Window && prop.accessPolicyMaxWindowSize >= Window);
        CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                                std::min<size_t>(prop.persistingL2CacheMaxSize, 1u << 20)));
        size_t actual;
        CUDA(cudaDeviceGetLimit(&actual, cudaLimitPersistingL2CacheSize));
        CHECK(actual >= Window);
        std::printf("L2 rank=%d reserve=%zu window=%u\n", i, actual, Window);
        CUDA(cudaStreamCreateWithFlags(&r.control, cudaStreamNonBlocking));
        CUDA(cudaMalloc(&r.probe, sizeof(Control)));
        CUDA(cudaMalloc(&r.flag, Window));
        CHECK(reinterpret_cast<uintptr_t>(r.flag) % 128 == 0);
        NCCL(ncclMemAlloc((void**)&r.agOut, n * Bytes));
        NCCL(ncclMemAlloc((void**)&r.rsIn, n * Bytes));
    }
    NCCL(ncclGroupStart());
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        NCCL(ncclCommWindowRegister(r.comm, r.agOut, n * Bytes, &r.agWindow, NCCL_WIN_COLL_SYMMETRIC));
        NCCL(ncclCommWindowRegister(r.comm, r.rsIn, n * Bytes, &r.rsWindow, NCCL_WIN_COLL_SYMMETRIC));
    }
    NCCL(ncclGroupEnd());
    ncclDevCommRequirements req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    req.lsaMultimem = true;
    req.lsaBarrierCount = Ctas;
    NCCL(ncclGroupStart());
    for (int i = 0; i < n; ++i) {
        CUDA(cudaSetDevice(i));
        NCCL(ncclDevCommCreate(team[i].comm, &req, &team[i].dev));
    }
    NCCL(ncclGroupEnd());
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        CHECK(r.dev.rank == i && r.dev.lsaSize == n);
        CHECK(r.dev.lsaBarrier.nBarriers >= static_cast<int>(Ctas));
        NCCL(ncclGetMultimemDevicePointer(r.agWindow, 0, r.dev.lsaMultimem, (void**)&r.agMc));
        NCCL(ncclGetMultimemDevicePointer(r.rsWindow, 0, r.dev.lsaMultimem, (void**)&r.rsMc));
        CHECK(r.agMc && r.rsMc);
        for (auto variant : {Baseline, Armed, Stream}) capture(r, variant);
        CUDA(cudaStreamSynchronize(r.stream));
    }
}

void writeFlag(Rank& r, unsigned value) {
    CUresult status = cuStreamWriteValue32(r.control, reinterpret_cast<CUdeviceptr>(r.flag), value, 0);
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        std::fprintf(stderr, "cuStreamWriteValue32(%u): %d %s\n", value, int(status), message ? message : "");
        std::exit(3);
    }
}

void request(Rank& r, Variant variant, unsigned delay) {
    if (variant == Stream) {
        waitWorkers<false><<<1, 1, 0, r.control>>>(r.probe, r.flag, delay);
        CUDA(cudaGetLastError());
        writeFlag(r, 1);
    } else {
        waitWorkers<true><<<1, 1, 0, r.control>>>(r.probe, r.flag, delay);
        CUDA(cudaGetLastError());
    }
    foreground<<<1, 1, 0, r.control>>>(r.probe);
    CUDA(cudaGetLastError());
    writeFlag(r, 0);
}

void record(Rank& r, Variant variant, int rep, unsigned rank, FILE* warps) {
    Control c{};
    CUDA(cudaMemcpy(&c, r.probe, sizeof(c), cudaMemcpyDeviceToHost));
    for (unsigned b = 0; b < Ctas; ++b) {
        for (unsigned w = 0; w < Workers; ++w) {
            const auto& x = c.worker[b][w];
            std::fprintf(warps, "%d,%s,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                         rep, names[variant], rank, b, w, x.step, c.pre, c.post, c.foreground,
                         c.clear, c.observed[b], x.park, c.released[b], x.resume);
        }
    }
    std::fflush(warps);
    CHECK(!c.error && c.ready == Ctas * Workers && c.pre && c.pre <= c.foreground);
    CHECK(variant == Stream ? !c.post : c.pre <= c.post && c.post <= c.foreground);
    CHECK(c.clear >= c.foreground + HoldNs);
    for (unsigned b = 0; b < Ctas; ++b) {
        CHECK(c.pre <= c.observed[b] && c.clear <= c.released[b]);
        for (unsigned w = 0; w < Workers; ++w) {
            const auto& x = c.worker[b][w];
            CHECK(x.step > 1 && x.step <= Steps && x.step == c.worker[b][w % Pairs].step);
            CHECK(c.observed[b] <= x.park && x.park < c.clear && c.released[b] <= x.resume);
        }
    }
}

void replay(std::vector<Rank>& team, Variant variant, unsigned seed, unsigned delay,
            int rep, FILE* events, FILE* warps) {
    const int n = team.size();
    const bool pause = variant == Stream || variant == Tail;
    std::printf("REPLAY rep=%d mode=%s seed=%u delay_ns=%u unix=%lld\n", rep, names[variant], seed, delay,
                static_cast<long long>(std::time(nullptr)));
    alarm(90);
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        CUDA(cudaMemsetAsync(r.agOut, 0xff, n * Bytes, r.stream));
        CUDA(cudaMemsetAsync(r.rsOut, 0xff, Bytes, r.stream));
        CUDA(cudaMemsetAsync(r.errors, 0, 2 * sizeof(unsigned), r.stream));
        CUDA(cudaMemsetAsync(r.flag, 0, Window, r.stream));
        CUDA(cudaMemsetAsync(r.probe, 0, sizeof(Control), r.stream));
        data<false><<<1024,256,0,r.stream>>>(r.agIn, r.agOut, r.rsIn, r.rsOut, r.errors, i, n, seed);
        CUDA(cudaGetLastError());
    }
    for (int i = 0; i < n; ++i) {
        CUDA(cudaSetDevice(i));
        CUDA(cudaStreamSynchronize(team[i].stream));
    }
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        CUDA(cudaEventRecord(r.start, r.stream));
        CUDA(cudaGraphLaunch(r.graphs[pause ? Stream : variant], r.stream));
        CUDA(cudaEventRecord(r.stop, r.stream));
    }
    // Submit every communication graph first. Each control stream only
    // depends on local GPU progress. Never compare timers across devices.
    if (pause) {
        for (int i = 0; i < n; ++i) {
            CUDA(cudaSetDevice(i));
            request(team[i], variant, delay);
        }
    }
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        CUDA(cudaEventSynchronize(r.stop));
        CUDA(cudaStreamSynchronize(r.control));
        data<true><<<1024,256,0,r.stream>>>(r.agIn, r.agOut, r.rsIn, r.rsOut, r.errors, i, n, seed);
        CUDA(cudaGetLastError());
    }
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        CUDA(cudaStreamSynchronize(r.stream));
        unsigned errors[2], flag;
        CUDA(cudaMemcpy(errors, r.errors, sizeof(errors), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(&flag, r.flag, sizeof(flag), cudaMemcpyDeviceToHost));
        CHECK(flag == 0 && errors[0] == 0 && errors[1] == 0);
        float ms;
        CUDA(cudaEventElapsedTime(&ms, r.start, r.stop));
        CHECK(ms > 0);
        std::fprintf(events, "%d,%s,%d,%u,%u,%.9f\n", rep, names[variant], i, seed, delay, ms);
        if (pause) record(r, variant, rep, i, warps);
    }
    std::fflush(events);
    alarm(0);
}

void finish(std::vector<Rank>& team) {
    NCCL(ncclGroupStart());
    for (unsigned i = 0; i < team.size(); ++i) {
        CUDA(cudaSetDevice(i));
        NCCL(ncclDevCommDestroy(team[i].comm, &team[i].dev));
    }
    NCCL(ncclGroupEnd());
    for (unsigned i = 0; i < team.size(); ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        for (auto g : r.graphs) CUDA(cudaGraphExecDestroy(g));
        NCCL(ncclCommWindowDeregister(r.comm, r.agWindow));
        NCCL(ncclCommWindowDeregister(r.comm, r.rsWindow));
        NCCL(ncclMemFree(r.agOut));
        NCCL(ncclMemFree(r.rsIn));
        CUDA(cudaFree(r.agIn));
        CUDA(cudaFree(r.rsOut));
        CUDA(cudaFree(r.errors));
        CUDA(cudaFree(r.probe));
        CUDA(cudaFree(r.flag));
        CUDA(cudaStreamDestroy(r.control));
        CUDA(cudaEventDestroy(r.start));
        CUDA(cudaEventDestroy(r.stop));
        CUDA(cudaStreamDestroy(r.stream));
        NCCL(ncclCommDestroy(r.comm));
    }
}
}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::vector<Rank> team(Ranks);
    initialize(team);
    std::printf("PAUSE_LAYOUT ranks=%u ctas=%u workers=%u controllers=1 steps=%u\n", Ranks, Ctas, Workers, Steps);
    FILE* events = std::fopen("events.csv", "wx");
    FILE* warps = std::fopen("warps.csv", "wx");
    CHECK(events && warps);
    std::fputs("rep,mode,rank,seed,delay_ns,ms\n", events);
    std::fputs("rep,mode,rank,cta,warp,step,pre,post,foreground,clear,observed,park,released,resume\n", warps);
    std::mt19937 rng(20261229);
    std::vector<Variant> order{Baseline, Armed, Stream, Tail};
    for (int rep = -2; rep < 32; ++rep) {
        std::shuffle(order.begin(), order.end(), rng);
        const unsigned seed = rng(), delay = 250000 + rng() % 50001;
        for (auto variant : order) replay(team, variant, seed, delay, rep, events, warps);
    }
    CHECK(!std::fclose(events) && !std::fclose(warps));
    finish(team);
    std::puts("PAUSE_OUTPUTS_VERIFIED");
}
