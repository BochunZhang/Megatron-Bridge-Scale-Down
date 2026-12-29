// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// One process per GPU. Keep the two communicators, addresses and data identical across graphs.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); std::exit(2); } } while (0)
#define CUDA(x) do { auto rc_ = (x); if (rc_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(rc_)); std::exit(3); } } while (0)
#define NCCL(x) do { auto rc_ = (x); if (rc_ != ncclSuccess) { std::fprintf(stderr, "NCCL %s: %s\n", #x, ncclGetErrorString(rc_)); std::exit(4); } } while (0)

namespace {
using Bf = __nv_bfloat16;
constexpr unsigned Ctas = 4, Threads = 512;
static_assert(sizeof(ncclUniqueId) == 128);
#ifdef AGRS_GB200
constexpr bool Gb200 = true;
constexpr unsigned N = AGRS_GPUS, Local = AGRS_LOCAL_GPUS;
constexpr size_t Bytes = size_t(AGRS_SIZE_MIB) << 20;
constexpr int Warmup = AGRS_WARMUP, Rounds = AGRS_ROUNDS, ProfileRounds = AGRS_PROFILE_ROUNDS;
static_assert(NCCL_VERSION_CODE == 23202 || NCCL_VERSION_CODE == 23203);
static_assert(N >= 3 && N <= 72 && Local && N % Local == 0 && Bytes % (N * 4096) == 0);
#else
constexpr bool Gb200 = false;
constexpr unsigned N = 4, Local = 4;
constexpr size_t Bytes = 512u << 20;
constexpr int Warmup = 3, Rounds = 30, ProfileRounds = 10;
static_assert(NCCL_VERSION_CODE == 23202 || NCCL_VERSION_CODE == 23203);
#endif
constexpr size_t Shard = Bytes / N / sizeof(Bf);

enum Op { Ag, Rs };
struct Mode {
    const char* name;
    Op first;
    bool pair, parallel;
};
constexpr Mode modes[] = {
    {"ag", Ag, false, false}, {"rs", Rs, false, false},
    {"ag_then_rs", Ag, true, false}, {"rs_then_ag", Rs, true, false},
    {"ag_parallel_rs", Ag, true, true}, {"rs_parallel_ag", Rs, true, true},
};

struct Collective {
    ncclComm_t comm;
    ncclWindow_t inWindow, outWindow;
    Bf *in, *out;
    size_t inBytes, outBytes;

    void init(ncclUniqueId id, unsigned rank, Op op) {
        NCCL(ncclCommInitRank(&comm, N, id, rank));
        inBytes = (op == Ag ? 1 : N) * Shard * sizeof(Bf);
        outBytes = (op == Ag ? N : 1) * Shard * sizeof(Bf);
        NCCL(ncclMemAlloc(reinterpret_cast<void**>(&in), inBytes));
        NCCL(ncclMemAlloc(reinterpret_cast<void**>(&out), outBytes));
        NCCL(ncclCommWindowRegister(comm, in, inBytes, &inWindow, NCCL_WIN_COLL_SYMMETRIC));
        NCCL(ncclCommWindowRegister(comm, out, outBytes, &outWindow, NCCL_WIN_COLL_SYMMETRIC));
        CHECK(inWindow && outWindow);
    }
    void destroy() {
        NCCL(ncclCommWindowDeregister(comm, inWindow));
        NCCL(ncclCommWindowDeregister(comm, outWindow));
        NCCL(ncclMemFree(in));
        NCCL(ncclMemFree(out));
        NCCL(ncclCommDestroy(comm));
    }
};

void rendezvous(int fd) {
    char token = 'R';
    CHECK(send(fd, &token, 1, MSG_NOSIGNAL) == 1);
    CHECK(recv(fd, &token, 1, MSG_WAITALL) == 1 && token == 'R');
}

__device__ unsigned value(size_t i, unsigned rank, unsigned seed) {
    // Keep every partial sum exactly representable in BF16 even at 72 ranks.
    unsigned x = unsigned(i) * 13u + unsigned(i >> 11) * 7u + unsigned(i >> 19) * 3u + seed;
    if constexpr (!Gb200) return 1 + (x + rank * 5u) % 23u;
    x ^= (rank + 1) * 0x9e3779b9u;
    x *= 0x85ebca6bu;
    x ^= x >> 16;
    return 1 + x % (256u / N);
}

template<bool Verify>
__global__ void data(Bf* agIn, Bf* agOut, Bf* rsIn, Bf* rsOut, unsigned rank, unsigned seed,
                     bool ag, bool rs, unsigned* errors) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < N * Shard; i += blockDim.x * gridDim.x) {
        if constexpr (!Verify) {
            if (i < Shard) agIn[i] = __float2bfloat16(float(value(i, rank, seed)));
            rsIn[i] = __float2bfloat16(float(value(i, rank, seed + 7)));
        } else {
            if (ag && __bfloat162float(agOut[i]) != value(i % Shard, i / Shard, seed)) atomicExch(errors, 1u);
            if (rs && i < Shard) {
                unsigned expected = 0;
                for (unsigned r = 0; r < N; ++r) expected += value(rank * Shard + i, r, seed + 7);
                if (__bfloat162float(rsOut[i]) != expected) atomicExch(errors + 1, 1u);
            }
        }
    }
}

struct Worker {
    unsigned rank;
    int fd;
    Collective ag, rs;
    cudaStream_t main, other;
    cudaEvent_t fork, join, start, end;
    cudaEvent_t beginOp[2], endOp[2];
    unsigned* errors;

    void launch(Op op, cudaStream_t stream) {
        if constexpr (Gb200) CUDA(cudaEventRecordWithFlags(beginOp[op], stream, cudaEventRecordExternal));
        if (op == Ag) {
            NCCL(ncclAllGather(ag.in, ag.out, Shard, ncclBfloat16, ag.comm, stream));
        } else {
            NCCL(ncclReduceScatter(rs.in, rs.out, Shard, ncclBfloat16, ncclSum, rs.comm, stream));
        }
        if constexpr (Gb200) CUDA(cudaEventRecordWithFlags(endOp[op], stream, cudaEventRecordExternal));
    }

    cudaGraphExec_t capture(const Mode& mode) {
        CUDA(cudaStreamBeginCapture(main, cudaStreamCaptureModeThreadLocal));
        if (mode.parallel) {
            CUDA(cudaEventRecord(fork, main));
            CUDA(cudaStreamWaitEvent(other, fork, 0));
        }
        launch(mode.first, main);
        if (mode.pair) launch(mode.first == Ag ? Rs : Ag, mode.parallel ? other : main);
        if (mode.parallel) {
            CUDA(cudaEventRecord(join, other));
            CUDA(cudaStreamWaitEvent(main, join, 0));
        }
        cudaGraph_t graph;
        CUDA(cudaStreamEndCapture(main, &graph));
        size_t count = 0;
        CUDA(cudaGraphGetNodes(graph, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        CUDA(cudaGraphGetNodes(graph, nodes.data(), &count));
        unsigned kernels = 0, seen = 0;
        for (auto node : nodes) {
            cudaGraphNodeType type;
            CUDA(cudaGraphNodeGetType(node, &type));
            if (type != cudaGraphNodeTypeKernel) continue;
            // NCCL launches via cuLaunchKernelEx. Inspect the driver node directly
            // without resolving its CUfunction to a runtime host stub.
            CUDA_KERNEL_NODE_PARAMS p{};
            CHECK(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &p) == CUDA_SUCCESS);
            CHECK(p.gridDimX == Ctas && p.gridDimY == 1 && p.gridDimZ == 1);
            CHECK(p.blockDimX == Threads && p.blockDimY == 1 && p.blockDimZ == 1);
            if constexpr (Gb200) {
                const char* name = nullptr;
                CHECK(cuFuncGetName(&name, p.func) == CUDA_SUCCESS && name);
                if (std::strstr(name, "AllGather_STMC")) seen |= 1u << Ag;
                if (std::strstr(name, "ReduceScatter_LDMC")) seen |= 1u << Rs;
                std::printf("KERNEL rank=%u mode=%s name=%s grid=%u block=%u\n", rank, mode.name,
                            name, p.gridDimX, p.blockDimX);
            }
            ++kernels;
        }
        CHECK(kernels == (mode.pair ? 2u : 1u));
        if constexpr (Gb200) CHECK(seen == (mode.pair ? 3u : 1u << mode.first));
        std::printf("GRAPH rank=%u mode=%s kernels=%u grid=4 block=512\n", rank, mode.name, kernels);
        cudaGraphExec_t exec;
        CUDA(cudaGraphInstantiate(&exec, graph, 0));
        CUDA(cudaGraphDestroy(graph));
        return exec;
    }

    float run(const Mode& mode, cudaGraphExec_t exec, unsigned seed) {
        alarm(90);
        CUDA(cudaMemsetAsync(ag.out, 0xff, ag.outBytes, main));
        CUDA(cudaMemsetAsync(rs.out, 0xff, rs.outBytes, main));
        CUDA(cudaMemsetAsync(errors, 0, 2 * sizeof(unsigned), main));
        data<false><<<1024, 256, 0, main>>>(ag.in, ag.out, rs.in, rs.out, rank, seed, true, true, errors);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(main));
        rendezvous(fd);
        CUDA(cudaEventRecord(start, main));
        CUDA(cudaGraphLaunch(exec, main));
        CUDA(cudaEventRecord(end, main));
        CUDA(cudaEventSynchronize(end));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, end));
        CHECK(ms > 0);
        // Every card has completed before any validation kernel can contend with its peers.
        rendezvous(fd);
        data<true><<<1024, 256, 0, main>>>(ag.in, ag.out, rs.in, rs.out, rank, seed,
                                          mode.pair || mode.first == Ag, mode.pair || mode.first == Rs, errors);
        CUDA(cudaGetLastError());
        unsigned failures[2];
        CUDA(cudaMemcpyAsync(failures, errors, sizeof(failures), cudaMemcpyDeviceToHost, main));
        CUDA(cudaStreamSynchronize(main));
        CHECK(failures[0] == 0 && failures[1] == 0);
        alarm(0);
        return ms;
    }
};

void execute(Worker& w, bool profile) {
    const unsigned localRank = w.rank % Local;
    CUDA(cudaSetDevice(localRank));
    int devices, driver, version;
    CUDA(cudaGetDeviceCount(&devices));
    CUDA(cudaDriverGetVersion(&driver));
    NCCL(ncclGetVersion(&version));
    CHECK(devices >= Local && version == NCCL_VERSION_CODE && driver >= 12090);
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, localRank));
    if constexpr (Gb200) {
        CHECK(prop.major == 10 && prop.minor == 0);
        std::printf("GPU rank=%u local=%u name=%s\n", w.rank, localRank, prop.name);
    } else {
        CHECK(devices == N && prop.major == 9 && std::strstr(prop.name, "H800"));
    }
    char uuid[33];
    for (int i = 0; i < 16; ++i) std::snprintf(uuid + i * 2, 3, "%02x", static_cast<unsigned char>(prop.uuid.bytes[i]));
    std::printf("DEVICE %u %d %s nccl=%d driver=%d\n", w.rank, int(getpid()), uuid, version, driver);
    ncclUniqueId ids[2];
    if (w.rank == 0) {
        NCCL(ncclGetUniqueId(ids));
        NCCL(ncclGetUniqueId(ids + 1));
        CHECK(send(w.fd, ids, sizeof(ids), MSG_NOSIGNAL) == sizeof(ids));
    } else {
        CHECK(recv(w.fd, ids, sizeof(ids), MSG_WAITALL) == sizeof(ids));
    }
    w.ag.init(ids[0], w.rank, Ag);
    w.rs.init(ids[1], w.rank, Rs);
    CUDA(cudaStreamCreateWithFlags(&w.main, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&w.other, cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&w.fork, cudaEventDisableTiming));
    CUDA(cudaEventCreateWithFlags(&w.join, cudaEventDisableTiming));
    CUDA(cudaEventCreate(&w.start));
    CUDA(cudaEventCreate(&w.end));
    if constexpr (Gb200) {
        for (auto op : {Ag, Rs}) {
            CUDA(cudaEventCreate(&w.beginOp[op]));
            CUDA(cudaEventCreate(&w.endOp[op]));
        }
    }
    CUDA(cudaMalloc(&w.errors, 2 * sizeof(unsigned)));
    std::array<cudaGraphExec_t, std::size(modes)> graphs;
    for (unsigned c = 0; c < graphs.size(); ++c) graphs[c] = w.capture(modes[c]);
    char path[64];
    std::snprintf(path, sizeof(path), "%s-%u.csv", profile ? "profile" : "time", w.rank);
    FILE* f = std::fopen(path, "wx");
    CHECK(f);
    std::fprintf(f, "rep,position,mode,seed,rank,ms%s\n", Gb200 ? ",ag_begin,ag_end,rs_begin,rs_end" : "");
    std::mt19937 rng(20261229);
    std::array<unsigned, std::size(modes)> order{0,1,2,3,4,5};
    auto rounds = [&](int begin, int stop) {
        for (int rep = begin; rep < stop; ++rep) {
            // Keep the collective order identical across hosts with different C++ libraries.
            if constexpr (Gb200) {
                for (unsigned i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng() % i]);
            } else {
                std::shuffle(order.begin(), order.end(), rng);
            }
            const unsigned seed = rng();
            for (unsigned pos = 0; pos < order.size(); ++pos) {
                auto idx = order[pos];
                if (!w.rank) std::printf("REPLAY %s %d %s\n", rep < 0 ? "warm" : profile ? "profile" : "time", rep, modes[idx].name);
                auto ms = w.run(modes[idx], graphs[idx], seed);
                std::fprintf(f, "%d,%u,%s,%u,%u,%.9f", rep, pos, modes[idx].name, seed, w.rank, ms);
                if constexpr (Gb200) {
                    for (auto op : {Ag, Rs}) {
                        if (!modes[idx].pair && modes[idx].first != op) {
                            std::fprintf(f, ",,");
                            continue;
                        }
                        float a, b;
                        CUDA(cudaEventElapsedTime(&a, w.start, w.beginOp[op]));
                        CUDA(cudaEventElapsedTime(&b, w.start, w.endOp[op]));
                        CHECK(a >= 0 && b > a && b <= ms);
                        std::fprintf(f, ",%.9f,%.9f", a, b);
                    }
                }
                std::fputc('\n', f);
                std::fflush(f);
            }
        }
    };
    rounds(-Warmup, 0);
    rendezvous(w.fd);
    if (profile && !localRank) CUDA(cudaProfilerStart());
    rendezvous(w.fd);
    rounds(0, profile ? ProfileRounds : Rounds);
    rendezvous(w.fd);
    if (profile && !localRank) CUDA(cudaProfilerStop());
    rendezvous(w.fd);
    CHECK(std::fclose(f) == 0);
    for (auto graph : graphs) CUDA(cudaGraphExecDestroy(graph));
    if constexpr (Gb200) {
        for (auto op : {Ag, Rs}) {
            CUDA(cudaEventDestroy(w.beginOp[op]));
            CUDA(cudaEventDestroy(w.endOp[op]));
        }
    }
    for (auto e : {w.start, w.end, w.fork, w.join}) CUDA(cudaEventDestroy(e));
    CUDA(cudaStreamDestroy(w.other));
    CUDA(cudaStreamDestroy(w.main));
    CUDA(cudaFree(w.errors));
    w.rs.destroy();
    w.ag.destroy();
    std::printf("VERIFIED rank=%u\n", w.rank);
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CHECK(argc == 4);
    Worker w{};
    w.rank = std::atoi(argv[1]);
    w.fd = std::atoi(argv[2]);
    CHECK(w.rank < N && (!std::strcmp(argv[3], "time") || !std::strcmp(argv[3], "profile")));
    execute(w, !std::strcmp(argv[3], "profile"));
    CHECK(send(w.fd, "D", 1, MSG_NOSIGNAL) == 1);
}
