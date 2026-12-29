// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "kernel.cuh"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(2); } } while (0)
#define CUDA(x) do { auto e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(3); } } while (0)
#define NCCL(x) do { auto e_ = (x); if (e_ != ncclSuccess) { std::fprintf(stderr, "NCCL %s: %s\n", #x, ncclGetErrorString(e_)); std::exit(4); } } while (0)

namespace {
using Kernel = void (*)(ncclDevComm_t, const uint4*, uint4*, const uint4*, uint4*, unsigned, Samples*);
struct Case {
    const char *name, *order;
    unsigned param;
    Kernel plain, traced;
};

template<Mode M, bool Relaxed>
void add(std::vector<Case>& cases, const char* name, const char* order, unsigned p) {
    cases.push_back({name, order, p, syncPair<M, Relaxed, false>, syncPair<M, Relaxed, true>});
}

template<bool R>
void policies(std::vector<Case>& cases) {
    const char* order = R ? "relaxed" : "acq_rel";
    add<Observe,R>(cases, "observe", order, 0);
    for (unsigned w : {1, 2, 4, 8, 16, 32}) add<Counter,R>(cases, "counter", order, w);
    add<Dual,R>(cases, "dual", order, 1);
    add<Asym,R>(cases, "asym", order, 1);
    for (unsigned k : {1, 2, 4, 8, 16}) add<End,R>(cases, "end", order, k);
    add<Loads,R>(cases, "loads", order, 1);
    add<Cross,R>(cases, "cross", order, 1);
    add<Split,R>(cases, "split", order, 1);
}

struct Rank {
    ncclComm_t comm;
    ncclDevComm_t dev{};
    ncclWindow_t agWindow, rsWindow;
    Bf *agIn, *agOut, *rsIn, *rsOut;
    uint4 *agMc, *rsMc;
    unsigned* errors;
    Samples* samples;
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

void capture(Rank& r, const Case& c, bool trace) {
    Kernel fn = trace ? c.traced : c.plain;
    CUDA(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal));
    fn<<<Ctas, Threads, 0, r.stream>>>(r.dev, reinterpret_cast<uint4*>(r.agIn), r.agMc, r.rsMc,
                                      reinterpret_cast<uint4*>(r.rsOut), c.param, r.samples);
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
    CHECK(p.func == reinterpret_cast<void*>(fn));
    CHECK(p.gridDim.x == Ctas && p.gridDim.y == 1 && p.gridDim.z == 1);
    CHECK(p.blockDim.x == Threads && p.blockDim.y == 1 && p.blockDim.z == 1);
    cudaGraphExec_t exec;
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    CUDA(cudaGraphDestroy(graph));
    r.graphs.push_back(exec);
}

void initialize(std::vector<Rank>& team, const std::vector<Case>& cases) {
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
#ifdef AGRS_GB200
        CHECK(prop.major == 10 && prop.minor == 0);
#else
        CHECK(devices == n && prop.major == 9 && std::strstr(prop.name, "H800"));
#endif
        std::printf("DEVICE_UUID %d ", i);
        for (unsigned char c : prop.uuid.bytes) std::printf("%02x", c);
        std::printf("\n");
        CUDA(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&r.start));
        CUDA(cudaEventCreate(&r.stop));
        CUDA(cudaMalloc(&r.agIn, Bytes));
        CUDA(cudaMalloc(&r.rsOut, Bytes));
        CUDA(cudaMalloc(&r.errors, 2 * sizeof(unsigned)));
        CUDA(cudaMalloc(&r.samples, sizeof(Samples)));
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
        for (const Case& c : cases) {
            capture(r, c, false);
            capture(r, c, true);
        }
    }
}

void replay(std::vector<Rank>& team, const Case& c, int idx, unsigned seed, int rep,
            const char* phase, FILE* events, FILE* progress) {
    const int n = team.size();
    const bool trace = !std::strcmp(phase, "trace");
    std::printf("REPLAY %s %d %d %s %s %u\n", phase, rep, idx, c.name, c.order, c.param);
    // Bound a broken handshake without adding clock reads to the measured kernel.
    alarm(90);
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        CUDA(cudaMemsetAsync(r.agOut, 0xff, n * Bytes, r.stream));
        CUDA(cudaMemsetAsync(r.rsOut, 0xff, Bytes, r.stream));
        CUDA(cudaMemsetAsync(r.errors, 0, 2 * sizeof(unsigned), r.stream));
        if (trace) CUDA(cudaMemsetAsync(r.samples, 0, sizeof(Samples), r.stream));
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
        CUDA(cudaGraphLaunch(r.graphs[2 * idx + trace], r.stream));
        CUDA(cudaEventRecord(r.stop, r.stream));
    }
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        CUDA(cudaEventSynchronize(r.stop));
        data<true><<<1024,256,0,r.stream>>>(r.agIn, r.agOut, r.rsIn, r.rsOut, r.errors, i, n, seed);
        CUDA(cudaGetLastError());
    }
    for (int i = 0; i < n; ++i) {
        auto& r = team[i];
        CUDA(cudaSetDevice(i));
        CUDA(cudaStreamSynchronize(r.stream));
        unsigned errors[2];
        CUDA(cudaMemcpy(errors, r.errors, sizeof(errors), cudaMemcpyDeviceToHost));
        CHECK(errors[0] == 0 && errors[1] == 0);
        float ms;
        CUDA(cudaEventElapsedTime(&ms, r.start, r.stop));
        CHECK(ms > 0);
        std::fprintf(events, "%s,%d,%d,%u,%s,%s,%u,%d,%.9f,%u\n",
                     phase, rep, idx, seed, c.name, c.order, c.param, i, ms, Ctas);
        if (trace) {
            Samples samples;
            CUDA(cudaMemcpy(&samples, r.samples, sizeof(samples), cudaMemcpyDeviceToHost));
            for (unsigned cta = 0; cta < Ctas; ++cta) {
                const auto& t = samples.t[cta];
                for (unsigned w = 0; w < Pairs; ++w) {
                    for (unsigned j = 0; j < Points; ++j) {
                        Tick ag = t[w][j], rs = t[w + Pairs][j];
                        CHECK(ag && rs);
                        CHECK(!j || (ag > t[w][j-1] && rs > t[w+Pairs][j-1]));
                        std::fprintf(progress, "%d,%d,%d,%u,%u,%u,%llu,%llu\n",
                                     rep, idx, i, cta, w, (j + 1) * Stride, ag, rs);
                    }
                }
            }
        }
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
        CUDA(cudaFree(r.samples));
        CUDA(cudaEventDestroy(r.start));
        CUDA(cudaEventDestroy(r.stop));
        CUDA(cudaStreamDestroy(r.stream));
        NCCL(ncclCommDestroy(r.comm));
    }
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CHECK(argc == 3);
    int n = std::atoi(argv[1]);
    const bool profile = !std::strcmp(argv[2], "profile");
    CHECK((n == 4 || n == 8) && (profile || !std::strcmp(argv[2], "time")));
    std::vector<Case> cases;
    add<Raw,false>(cases, "raw", "none", 0);
    for (unsigned p : {256,512,768,1024,1152,1280,1408,1536,1664,1792,1920,2048,2304,2560,2816,3072,3584,4096})
        add<Pause,false>(cases, "pause", "none", p);
    policies<false>(cases);
    policies<true>(cases);
    std::vector<Rank> team(n);
    initialize(team, cases);
    std::printf("SYNC_LAYOUT ctas=%u threads=%u steps=%u\n", Ctas, Threads, Steps);
    std::vector<int> order(cases.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(20261229);
    FILE* events = std::fopen(profile ? "profile.csv" : "events.csv", "wx");
    FILE* progress = profile ? nullptr : std::fopen("progress.csv","wx");
    CHECK(events && (profile || progress));
    std::fprintf(events, "phase,rep,case,seed,mode,order,param,rank,ms,ctas\n");
    if (progress) std::fprintf(progress, "rep,case,rank,cta,pair,tile,ag_ns,rs_ns\n");
    auto run = [&](const char* phase, int count) {
        for (int rep = 0; rep < count; ++rep) {
            std::shuffle(order.begin(), order.end(), rng);
            const unsigned seed = rng();
            for (int idx : order) replay(team, cases[idx], idx, seed, rep, phase, events, progress);
        }
    };
    run("warm", 2);
    if (profile) {
        CUDA(cudaSetDevice(0));
        CUDA(cudaProfilerStart());
        run("profile", 4);
        CUDA(cudaSetDevice(0));
        CUDA(cudaProfilerStop());
    } else {
        run("time", 30);
        run("trace", 4);
    }
    CHECK(std::fclose(events) == 0);
    if (progress) CHECK(std::fclose(progress) == 0);
    finish(team);
    std::puts("SYNC_OUTPUTS_VERIFIED");
}
