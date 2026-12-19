// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// T0-T3 own training NCCL A. P0 replaces T0 only on multicast NCCL B.
#include "multicast_ipc.h"
#include <cublas_v2.h>
#include <nccl.h>

extern "C" ncclResult_t ncclMultimemCeAllGather(const void*, void*, size_t, size_t, ncclComm_t, cudaStream_t);
#define NCCL(call) do { auto rc = (call); if (rc != ncclSuccess) { \
    std::fprintf(stderr, "%d %s: %s\n", __LINE__, #call, ncclGetErrorString(rc)); std::exit(1); } } while (0)
constexpr int n = 4;
constexpr size_t outputBytes = n * shard, poolBytes = 256ULL << 20;
constexpr int dim = 8192, depth = 4096;
constexpr int samples = 6;

struct Compute {
    cublasHandle_t blas;
    void *a, *b, *c;
    float alpha = 1, beta = 0;

    void init(cudaStream_t stream) {
        REQUIRE(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS);
        REQUIRE(cublasSetStream(blas, stream) == CUBLAS_STATUS_SUCCESS);
        CUDA(cudaMalloc(&a, dim * depth * 2));
        CUDA(cudaMalloc(&b, dim * depth * 2));
        CUDA(cudaMalloc(&c, dim * dim * 2));
        // BF16 ones, so each output is 4096.
        CUDA(cuMemsetD16Async((CUdeviceptr)a, 0x3f80, dim * depth, stream));
        CUDA(cuMemsetD16Async((CUdeviceptr)b, 0x3f80, dim * depth, stream));
        launch();
        CUDA(cudaStreamSynchronize(stream));
    }
    void launch() {
        for (int j = 0; j < 4; ++j)
            REQUIRE(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, depth, &alpha,
                                 a, CUDA_R_16BF, dim, b, CUDA_R_16BF, depth, &beta, c, CUDA_R_16BF,
                                 dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
    }
    void finish() {
        uint16_t value;
        CUDA(cudaMemcpy(&value, c, sizeof(value), cudaMemcpyDeviceToHost));
        REQUIRE(value == 0x4580);
        REQUIRE(cublasDestroy(blas) == CUBLAS_STATUS_SUCCESS);
        CUDA(cudaFree(a)); CUDA(cudaFree(b)); CUDA(cudaFree(c));
    }
};

static void worker(int role, int socket, bool graph) {
    bool proxy = role == 4, train0 = role == 0;
    int rank = proxy ? 0 : role;
    int device = proxy ? 1 : rank;
    CUDA(cudaSetDevice(device));
    auto uuid = gpuUuid(device);
    REQUIRE(uuid == std::getenv("CREATOR_EXPECTED_UUID"));
    std::printf("pid=%d role=%d rank=%d device=%d uuid=%s\n", getpid(), role, rank, device, uuid.c_str());
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    ncclUniqueId ids[2];
    REQUIRE(recv(socket, ids, sizeof(ids), MSG_WAITALL) == sizeof(ids));
    ncclComm_t train = nullptr, ag = nullptr;
    if (!proxy) {
        NCCL(ncclCommInitRank(&train, n, ids[0], rank));
        int* buffer;
        CUDA(cudaMalloc(&buffer, sizeof(int)));
        CUDA(cudaMemcpy(buffer, &rank, sizeof(int), cudaMemcpyHostToDevice));
        NCCL(ncclAllReduce(buffer, buffer, 1, ncclInt, ncclSum, train, stream));
        CUDA(cudaStreamSynchronize(stream));
        int sum;
        CUDA(cudaMemcpy(&sum, buffer, sizeof(sum), cudaMemcpyDeviceToHost));
        REQUIRE(sum == 6);
        CUDA(cudaFree(buffer));
        std::printf("role=%d training AllReduce ok\n", role);
    }
    ncclWindow_t window = nullptr;
    void* pool = nullptr;
    Handle imported = 0;
    if (!train0) {
        NCCL(ncclCommInitRank(&ag, n, ids[1], rank));
        NCCL(ncclMemAlloc(&pool, poolBytes));
        NCCL(ncclCommWindowRegister(ag, pool, poolBytes, &window, NCCL_WIN_COLL_SYMMETRIC));
        if (proxy) {
            Handle handle;
            CUDA(cuMemRetainAllocationHandle(&handle, pool));
            int fd;
            CUDA(cuMemExportToShareableHandle(&fd, handle, fdType, 0));
            passFd(socket, fd);
            close(fd);
            CUDA(cuMemRelease(handle));
        }
    } else {
        int fd = passFd(socket);
        CUDA(cuMemImportFromShareableHandle(&imported, reinterpret_cast<void*>(uintptr_t(fd)), fdType));
        close(fd);
        pool = reinterpret_cast<void*>(mapBuffer(imported, poolBytes, device));
    }
    auto src = static_cast<unsigned char*>(pool) + outputBytes;
    CUdeviceptr request = reinterpret_cast<CUdeviceptr>(src + shard);
    CUdeviceptr done = request + 128;
    Compute compute{};
    if (train0) {
        compute.init(stream);
        CUDA(cudaMemset(reinterpret_cast<void*>(request), 0, 256));
        CUDA(cudaDeviceSynchronize());
    }
    std::printf("role=%d pool=%p ready\n", role, pool);
    barrier(socket);
    auto signal = [&](CUdeviceptr flag) {
        CUstreamBatchMemOpParams op{};
        op.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        op.writeValue.address = flag;
        op.writeValue.value = 1;
        CUDA(cuStreamBatchMemOp(stream, 1, &op, 0));
    };
    auto consume = [&](CUdeviceptr flag) {
        CUstreamBatchMemOpParams ops[2]{};
        ops[0].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        ops[0].waitValue.address = flag;
        ops[0].waitValue.value = 1;
        ops[0].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
        ops[1].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[1].writeValue.address = flag;
        ops[1].writeValue.value = 0;
        CUDA(cuStreamBatchMemOp(stream, 2, ops, 0));
    };
    auto step = [&](bool overlap) {
        if (train0) {
            signal(request);
            if (overlap) compute.launch();
            consume(done);
            if (!overlap) compute.launch();
        } else {
            if (proxy) consume(request);
            NCCL(ncclMultimemCeAllGather(src, pool, shard, 0, ag, stream));
            if (proxy) signal(done);
        }
    };
    std::vector<unsigned char> host(outputBytes);
    for (int overlap = 0; overlap <= 1; ++overlap) {
        cudaGraph_t captured{};
        cudaGraphExec_t exec{};
        for (int i = 0; i < samples; ++i) {
            // First iteration primes the NCCL CE resources outside capture.
            if (graph && i == 1) {
                CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                step(overlap);
                CUDA(cudaStreamEndCapture(stream, &captured));
                CUDA(cudaGraphInstantiate(&exec, captured, 0));
            }
            int seed = 1 + n * (i + samples * overlap);
            if (!proxy) {
                CUDA(cudaMemsetAsync(pool, 0, outputBytes, stream));
                CUDA(cudaMemsetAsync(src, seed + rank, shard, stream));
            }
            CUDA(cudaStreamSynchronize(stream));
            barrier(socket); // coordinate validation rounds, never between request and completion
            if (exec) CUDA(cudaGraphLaunch(exec, stream));
            else step(overlap);
            CUDA(cudaStreamSynchronize(stream));
            if (!proxy) {
                CUDA(cudaMemcpy(host.data(), pool, outputBytes, cudaMemcpyDeviceToHost));
                for (int r = 0; r < n; ++r)
                    REQUIRE(std::all_of(host.begin()+r*shard, host.begin()+(r+1)*shard,
                                        [=](unsigned char c){return c == seed + r;}));
            }
            std::printf("role=%d overlap=%d round=%d replay=%d ok\n", role, overlap, i, exec != nullptr);
        }
        if (exec) {
            CUDA(cudaGraphExecDestroy(exec));
            CUDA(cudaGraphDestroy(captured));
        }
    }
    if (train0) {
        compute.finish();
        CUDA(cuMemUnmap((CUdeviceptr)pool, poolBytes));
        CUDA(cuMemAddressFree((CUdeviceptr)pool, poolBytes));
        CUDA(cuMemRelease(imported));
    }
    barrier(socket);
    if (!train0) {
        NCCL(ncclCommWindowDeregister(ag, window));
        NCCL(ncclCommDestroy(ag));
        NCCL(ncclMemFree(pool));
    }
    if (!proxy) NCCL(ncclCommDestroy(train));
    CUDA(cudaStreamDestroy(stream));
    std::printf("verified role=%d\n", role);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 4) {
        worker(std::atoi(argv[2]), std::atoi(argv[3]), !std::strcmp(argv[1], "graph"));
        return 0;
    }
    REQUIRE(argc == 2 && (!std::strcmp(argv[1], "graph") || !std::strcmp(argv[1], "eager")));
    int sockets[5];
    for (int role = 0; role < 5; ++role) {
        int pair[2];
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        pid_t child = fork();
        REQUIRE(child >= 0);
        if (!child) {
            close(pair[0]);
            for (int i = 0; i < role; ++i) close(sockets[i]);
            configureWorker(role == 4 ? "G" : "A0", role % n, n);
            execl(argv[0], argv[0], argv[1], std::to_string(role).c_str(), std::to_string(pair[1]).c_str(), nullptr);
            _exit(127);
        }
        close(pair[1]);
        sockets[role] = pair[0];
    }
    ncclUniqueId ids[2];
    for (auto& id : ids) NCCL(ncclGetUniqueId(&id));
    for (auto sock : sockets) REQUIRE(write(sock, ids, sizeof(ids)) == sizeof(ids));
    int fd = passFd(sockets[4]);
    passFd(sockets[0], fd);
    close(fd);
    for (int round = 0; round < 2 + 2 * samples; ++round) {
        char token;
        for (auto sock : sockets) REQUIRE(read(sock, &token, 1) == 1 && token == 'B');
        for (auto sock : sockets) REQUIRE(write(sock, &token, 1) == 1);
    }
    for (auto sock : sockets) {
        close(sock);
        int status;
        REQUIRE(wait(&status) > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
}
