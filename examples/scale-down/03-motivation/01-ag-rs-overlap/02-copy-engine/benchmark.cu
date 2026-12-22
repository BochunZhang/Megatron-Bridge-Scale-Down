// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <nccl.h>
#include <nccl_device.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <initializer_list>

extern "C" {
void* ncclCeProxyCreate(int, int, const ncclUniqueId*, const char*);
void* ncclCeProxyAllocate(void*, size_t);
void ncclCeProxyGather(void*, uintptr_t, uintptr_t, size_t, size_t, cudaStream_t, bool);
void ncclCeProxyGraph(void*, int, uintptr_t);
void ncclCeProxyDestroy(void*);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s failed\n", __LINE__, #x); std::exit(1); } } while (0)
#define CUDA(x) do { auto err = (x); if (err != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(err)); CHECK(false); } } while (0)
#define NCCL(x) do { auto err = (x); if (err != ncclSuccess) { std::fprintf(stderr, "%s\n", ncclGetErrorString(err)); CHECK(false); } } while (0)

static void rendezvous(int fd) {
    char c = 'R';
    CHECK(send(fd, &c, 1, MSG_NOSIGNAL) == 1);
    CHECK(recv(fd, &c, 1, MSG_WAITALL) == 1 && c == 'R');
}

int main(int argc, char** argv) {
    CHECK(argc == 7);
    int rank = atoi(argv[1]), n = atoi(argv[2]), ctas = atoi(argv[3]), fd = atoi(argv[5]);
    constexpr size_t total = 1ULL << 30;
    CHECK((n == 4 || n == 8) && rank >= 0 && rank < n);
    size_t bytes = total / n, chunk = size_t(atoi(argv[4])) << 20;
    int count;
    CUDA(cudaGetDeviceCount(&count));
    CHECK(count >= n);
    CUDA(cudaSetDevice(rank));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, rank));
    CHECK(strstr(prop.name, "H800") && prop.major == 9);
    ncclUniqueId ids[2];
    static_assert(sizeof(ids) == 256);
    if (!rank) {
        NCCL(ncclGetUniqueId(&ids[0]));
        NCCL(ncclGetUniqueId(&ids[1]));
        CHECK(send(fd, ids, sizeof(ids), MSG_NOSIGNAL) == sizeof(ids));
    } else {
        CHECK(recv(fd, ids, sizeof(ids), MSG_WAITALL) == sizeof(ids));
    }
    ncclComm_t comm;
    NCCL(ncclCommInitRank(&comm, n, ids[0], rank));
    void* proxy = ncclCeProxyCreate(n, rank, &ids[1], argv[6]);
    void *src, *input, *output;
    NCCL(ncclMemAlloc(&src, bytes));
    void* dst = ncclCeProxyAllocate(proxy, total);
    NCCL(ncclMemAlloc(&input, total));
    CUDA(cudaMalloc(&output, bytes));
    ncclWindow_t window{};
    NCCL(ncclCommWindowRegister(comm, input, total, &window, NCCL_WIN_COLL_SYMMETRIC));
    CHECK(window);
    ncclDevCommRequirements req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    req.lsaMultimem = true;
    req.lsaBarrierCount = ctas;
    ncclDevComm_t dev{};
    NCCL(ncclDevCommCreate(comm, &req, &dev));
    ncclMultimemPlanTask_t task{};
    task.task = {input, output, bytes / 2, ncclBfloat16, ncclSum, ncclMultimemRS};
    ncclMultimemPlan_t plan{};
    NCCL(ncclMultimemPlanCreate(&plan, comm, &dev, ctas, 0, &task, 1));
    cudaStream_t ag, rs;
    CUDA(cudaStreamCreateWithFlags(&ag, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking));
    cudaEvent_t start, reduced, joined;
    CUDA(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
    CUDA(cudaEventCreateWithFlags(&reduced, cudaEventDisableTiming));
    CUDA(cudaEventCreateWithFlags(&joined, cudaEventDisableTiming));
    CUDA(cudaMemset(src, rank + 1, bytes));
    // BF16 0x3f3f multiplied by 4 or 8 is exact.
    CUDA(cudaMemset(input, 0x3f, total));
    CUDA(cudaDeviceSynchronize());
    rendezvous(fd);
    auto pair = [&](bool capture) {
        CUDA(cudaEventRecord(start, ag));
        CUDA(cudaStreamWaitEvent(rs, start, 0));
        NCCL(ncclMultimemPlanLaunch(plan, rs));
        ncclCeProxyGather(proxy, uintptr_t(src), uintptr_t(dst), bytes, chunk, ag, capture);
        CUDA(cudaEventRecord(reduced, rs));
        CUDA(cudaStreamWaitEvent(ag, reduced, 0));
    };
    pair(false);  // Map rank zero's input before graph capture.
    CUDA(cudaStreamSynchronize(ag));
    rendezvous(fd);
    ncclCeProxyGraph(proxy, 0, 1);
    CUDA(cudaStreamBeginCapture(ag, cudaStreamCaptureModeThreadLocal));
    pair(true);
    cudaGraph_t graph;
    CUDA(cudaStreamEndCapture(ag, &graph));
    ncclCeProxyGraph(proxy, 1, 1);
    cudaGraphExec_t exec;
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    auto replay = [&]() {
        ncclCeProxyGraph(proxy, 2, 1);
        CUDA(cudaGraphLaunch(exec, ag));
        // AG includes the worker's done flag and the RS event join.
        CUDA(cudaEventRecord(joined, ag));
        CUDA(cudaEventSynchronize(joined));
        rendezvous(fd);  // No rank can submit either operation of the next round early.
    };
    replay();
    CUDA(cudaMemset(output, 0, bytes));
    CUDA(cudaMemset(src, rank + 17, bytes));
    CUDA(cudaDeviceSynchronize());
    rendezvous(fd);
    CUDA(cudaProfilerStart());
    usleep(300000);
    rendezvous(fd);
    for (int i = 0; i < 10; ++i) replay();
    usleep(600000);
    rendezvous(fd);
    CUDA(cudaProfilerStop());
    uint16_t val;
    for (size_t offset = 0; offset < bytes; offset += (chunk ? chunk : bytes)) {
        for (size_t pos : {offset, offset + (chunk ? chunk : bytes) - 2}) {
            for (int r = 0; r < n; ++r) {
                CUDA(cudaMemcpy(&val, (char*)dst + r * bytes + pos, 2, cudaMemcpyDeviceToHost));
                CHECK(val == (17 + r) * 257);
            }
            CUDA(cudaMemcpy(&val, (char*)output + pos, 2, cudaMemcpyDeviceToHost));
            CHECK(val == (n == 4 ? 0x403f : 0x40bf));
        }
    }
    rendezvous(fd);
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    NCCL(ncclMultimemPlanDestroy(plan));
    ncclCeProxyDestroy(proxy);
    NCCL(ncclDevCommDestroy(comm, &dev));
    NCCL(ncclCommWindowDeregister(comm, window));
    NCCL(ncclMemFree(input));
    NCCL(ncclMemFree(src));
    CUDA(cudaFree(output));
    NCCL(ncclCommDestroy(comm));
    for (auto event : {start, reduced, joined}) CUDA(cudaEventDestroy(event));
    CUDA(cudaStreamDestroy(rs));
    CUDA(cudaStreamDestroy(ag));
    std::fprintf(stderr, "PASS rank=%d gpu=%s rounds=10 chunk=%zu ctas=%d\n", rank, prop.name, chunk, ctas);
}
