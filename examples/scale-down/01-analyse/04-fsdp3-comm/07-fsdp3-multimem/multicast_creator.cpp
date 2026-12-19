// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Two or four ranks on one NVSwitch node. A/D use host barriers. A0/E/H1/H2 use a separate multicast flag window.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "pid=%d line=%d failed: %s\n", getpid(), __LINE__, #x); std::exit(1); } } while (0)
static void check(CUresult rc, int line) {
    if (rc == CUDA_SUCCESS) return;
    const char* msg = nullptr;
    cuGetErrorString(rc, &msg);
    std::fprintf(stderr, "pid=%d line=%d driver error %d: %s\n", getpid(), line, rc, msg ? msg : "?");
    std::exit(1);
}
static void check(cudaError_t rc, int line) {
    if (rc == cudaSuccess) return;
    std::fprintf(stderr, "pid=%d line=%d runtime error: %s\n", getpid(), line, cudaGetErrorString(rc));
    std::exit(1);
}
#define CUDA(x) check((x), __LINE__)
using Handle = CUmemGenericAllocationHandle;
constexpr auto fdType = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
constexpr size_t shard = 32ULL << 20;

static int passFd(int sock, int fd = -1) {
    char token = 'F';
    iovec io{&token, 1};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr msg{};
    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
    if (fd >= 0) {
        auto* h = CMSG_FIRSTHDR(&msg);
        h->cmsg_level = SOL_SOCKET;
        h->cmsg_type = SCM_RIGHTS;
        h->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(h), &fd, sizeof(fd));
        REQUIRE(sendmsg(sock, &msg, 0) == 1);
    } else {
        REQUIRE(recvmsg(sock, &msg, 0) == 1 && !(msg.msg_flags & MSG_CTRUNC));
        auto* h = CMSG_FIRSTHDR(&msg);
        REQUIRE(h && h->cmsg_level == SOL_SOCKET && h->cmsg_type == SCM_RIGHTS && h->cmsg_len == CMSG_LEN(sizeof(int)));
        std::memcpy(&fd, CMSG_DATA(h), sizeof(fd));
    }
    return fd;
}

static void barrier(int sock) {
    char token = 'B';
    REQUIRE(write(sock, &token, 1) == 1 && read(sock, &token, 1) == 1 && token == 'B');
}

static CUdeviceptr mapBuffer(Handle handle, size_t size, int rank) {
    CUdeviceptr ptr;
    CUDA(cuMemAddressReserve(&ptr, size, 0, 0, 0));
    CUDA(cuMemMap(ptr, size, 0, handle, 0));
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = rank;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUDA(cuMemSetAccess(ptr, size, &access, 1));
    return ptr;
}

static std::string gpuUuid(int ordinal) {
    CUuuid id{};
    CUDA(cuDeviceGetUuid(&id, ordinal));
    const char digits[] = "0123456789abcdef";
    std::string uuid = "GPU-";
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) uuid += '-';
        unsigned char value = id.bytes[i];
        uuid += digits[value >> 4];
        uuid += digits[value & 15];
    }
    return uuid;
}

// The parent never initializes CUDA. Each worker receives the same allocated
// devices, permuted before exec. Rank, creator, buffer offsets and GPU UUID stay fixed.
static int ordinalFor(const std::string& mode, int rank, int n) {
    if (mode == "G") return 1;
    if (mode == "R") return (rank + 1) % n;
    return rank;
}

static void configureWorker(const std::string& mode, int rank, int n) {
    const char* raw = std::getenv("CREATOR_UUIDS");
    if (!raw) {
        REQUIRE(mode != "G" && mode != "R");
        return;
    }
    std::string list(raw), order;
    std::vector<std::string> ids;
    for (int i = 0; i < n; ++i) {
        auto end = list.find(',');
        REQUIRE((end == std::string::npos) == (i == n - 1));
        ids.push_back(list.substr(0, end));
        REQUIRE(ids.back().size() == 40 && ids.back().find("GPU-") == 0);
        if (i + 1 < n) list.erase(0, end + 1);
    }
    int first = (rank + n - ordinalFor(mode, rank, n)) % n;
    for (int i = 0; i < n; ++i) {
        if (i) order += ',';
        order += ids[(first + i) % n];
    }
    REQUIRE(setenv("CUDA_VISIBLE_DEVICES", order.c_str(), 1) == 0);
    REQUIRE(setenv("CREATOR_EXPECTED_UUID", ids[rank].c_str(), 1) == 0);
}

// All ranks join each object. Rank 0 relays the FD when rank 1 created it.
template<class Sync>
static void crossGather(int rank, int n, const std::vector<int>& peers, const std::string& mode, Sync syncRanks) {
    const int device = ordinalFor(mode, rank, n);
    CUDA(cudaSetDevice(device));
    const auto uuid = gpuUuid(device);
    if (const char* expected = std::getenv("CREATOR_EXPECTED_UUID")) REQUIRE(uuid == expected);
    std::printf("mapping pid=%d rank=%d device=%d uuid=%s\n", getpid(), rank, device, uuid.c_str());
    const bool split = mode == "H2";
    const bool dual = split || mode == "H1";
    CUmulticastObjectProp prop{};
    prop.numDevices = n;
    prop.handleTypes = fdType;
    prop.size = n * shard;
    size_t gran;
    CUDA(cuMulticastGetGranularity(&gran, &prop, CU_MULTICAST_GRANULARITY_MINIMUM));
    REQUIRE(shard % gran == 0);
    CUmemAllocationProp alloc{};
    alloc.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    alloc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    alloc.location.id = device;
    alloc.requestedHandleTypes = fdType;
    const size_t bytes = n * shard;
    Handle data, flags;
    CUDA(cuMemCreate(&data, bytes, &alloc, 0));
    CUDA(cuMemCreate(&flags, gran, &alloc, 0));
    auto receive = mapBuffer(data, bytes, device);
    auto localFlags = mapBuffer(flags, gran, device);
    struct Window { Handle handle; CUdeviceptr base; size_t length; };
    std::vector<Window> windows;
    auto bind = [&](int owner, Handle backing, size_t offset, size_t length) {
        Handle handle = 0;
        int fd = -1;
        if (rank == owner) {
            prop.size = length;
            CUDA(cuMulticastCreate(&handle, &prop));
            CUDA(cuMemExportToShareableHandle(&fd, handle, fdType, 0));
            if (owner) passFd(peers.front(), fd);
        } else {
            fd = passFd(rank == 0 ? peers.at(owner - 1) : peers.front());
            CUDA(cuMemImportFromShareableHandle(&handle, reinterpret_cast<void*>(uintptr_t(fd)), fdType));
        }
        if (rank == 0) {
            for (int r = 1; r < n; ++r) if (r != owner) passFd(peers.at(r - 1), fd);
        }
        close(fd);
        CUDA(cuMulticastAddDevice(handle, device));
        syncRanks();
        CUDA(cuMulticastBindMem(handle, 0, backing, offset, length, 0));
        syncRanks();
        auto base = mapBuffer(handle, length, device);
        windows.push_back({handle, base, length});
        return base;
    };
    // H1 aliases the entire receive buffer. H2 binds only disjoint slots.
    auto a = bind(mode == "E" ? 1 : 0, data, split ? shard : 0, split ? bytes - shard : bytes);
    auto b = dual ? bind(1, data, 0, split ? shard : bytes) : 0;
    auto signal = bind(0, flags, 0, gran);
    auto target = dual && rank == 0 ? b : a + (split ? rank - 1 : rank) * shard;
    std::printf("mode=%s rank=%d data_creator=%d sync_creator=0 gran=%zu\n",
                mode.c_str(), rank, mode == "E" || (dual && rank == 0), gran);
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    void *src = nullptr, *one = nullptr;
    CUDA(cudaMalloc(&src, shard));
    CUDA(cudaMalloc(&one, sizeof(uint32_t)));
    CUDA(cudaMemsetAsync(one, 1, sizeof(uint32_t), stream));
    CUDA(cudaMemsetAsync(reinterpret_cast<void*>(localFlags), 0, gran, stream));
    CUDA(cudaStreamSynchronize(stream));
    syncRanks();
    // Alternate ready and complete slots. Reset each bank before reaching the
    // opposite barrier, so no rank can overwrite an unconsumed flag on replay.
    auto fence = [&](size_t bank) {
        CUDA(cudaMemcpyAsync(reinterpret_cast<void*>(signal + bank + rank * 4), one, 4,
                             cudaMemcpyDeviceToDevice, stream));
        CUstreamBatchMemOpParams ops[8]{};
        unsigned count = 0;
        for (int peer = 0; peer < n; ++peer) {
            auto& wait = ops[count++].waitValue;
            wait.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
            wait.address = localFlags + bank + peer * 4;
            wait.value = 0x01010101;
            wait.flags = CU_STREAM_WAIT_VALUE_EQ;
        }
        for (int peer = 0; peer < n; ++peer) {
            auto& reset = ops[count++].writeValue;
            reset.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            reset.address = localFlags + bank + peer * 4;
            reset.value = 0;
            reset.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
        }
        CUDA(cuStreamBatchMemOp(stream, count, ops, 0));
    };
    auto gather = [&]() {
        fence(0);
        CUDA(cudaMemcpyAsync(reinterpret_cast<void*>(target), src, shard, cudaMemcpyDeviceToDevice, stream));
        fence(128);
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gather();
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    std::vector<unsigned char> host(bytes);
    for (int i = 0; i < 10; ++i) {
        CUDA(cudaMemsetAsync(src, 1 + n * i + rank, shard, stream));
        CUDA(cudaMemsetAsync(reinterpret_cast<void*>(receive), 0, bytes, stream));
        if (i < 5) gather();
        else CUDA(cudaGraphLaunch(exec, stream));
        CUDA(cudaMemcpyAsync(host.data(), reinterpret_cast<void*>(receive), bytes, cudaMemcpyDeviceToHost, stream));
        CUDA(cudaStreamSynchronize(stream));
        for (int r = 0; r < n; ++r) {
            REQUIRE(std::all_of(host.begin() + r * shard, host.begin() + (r + 1) * shard,
                                [=](unsigned char c) { return c == 1 + n * i + r; }));
        }
    }
    std::printf("rank=%d verified eager=5 graph=5 bytes_per_copy=%zu\n", rank, shard);
    syncRanks();
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(one));
    CUDA(cudaFree(src));
    auto unmap = [](CUdeviceptr address, size_t length) {
        CUDA(cuMemUnmap(address, length));
        CUDA(cuMemAddressFree(address, length));
    };
    for (auto w : windows) {
        unmap(w.base, w.length);
        CUDA(cuMulticastUnbind(w.handle, device, 0, w.length));
        CUDA(cuMemRelease(w.handle));
    }
    unmap(receive, bytes);
    unmap(localFlags, gran);
    CUDA(cuMemRelease(data));
    CUDA(cuMemRelease(flags));
}

static void run(int rank, int n, const std::vector<int>& peers, int helper, const std::string& mode) {
    // Star barrier. Only rank zero talks to the other ranks, outside GPU capture.
    auto syncRanks = [&]() {
        char token = 'B';
        if (rank == 0) {
            for (int peer : peers) REQUIRE(read(peer, &token, 1) == 1 && token == 'B');
            for (int peer : peers) REQUIRE(write(peer, &token, 1) == 1);
        } else {
            barrier(peers.front());
        }
    };
    if (mode != "A" && mode != "D") {
        crossGather(rank, n, peers, mode, syncRanks);
        return;
    }
    // The helper creates on device 0 but never joins the team or copies data.
    CUDA(cudaSetDevice(std::max(0, rank)));
    CUmulticastObjectProp prop{};
    prop.numDevices = n;
    prop.handleTypes = fdType;
    prop.size = n * shard;
    size_t gran;
    CUDA(cuMulticastGetGranularity(&gran, &prop, CU_MULTICAST_GRANULARITY_MINIMUM));
    const size_t size = prop.size = (prop.size + gran - 1) / gran * gran;
    Handle mc = 0;
    const bool creator = rank < 0 || (rank == 0 && helper < 0);
    int fd = -1;
    if (creator) {
        CUDA(cuMulticastCreate(&mc, &prop));
        CUDA(cuMemExportToShareableHandle(&fd, mc, fdType, 0));
    } else {
        fd = passFd(rank == 0 ? helper : peers.front());
        CUDA(cuMemImportFromShareableHandle(&mc, reinterpret_cast<void*>(uintptr_t(fd)), fdType));
    }
    std::printf("pid=%d rank=%d %s\n", getpid(), rank, creator ? "creator" : "importer");
    if (rank < 0) passFd(helper, fd);
    if (rank == 0) for (int peer : peers) passFd(peer, fd);
    close(fd);
    if (rank < 0) {
        barrier(helper);  // retain creator reference until all ranks finish
        CUDA(cuMemRelease(mc));
        return;
    }
    CUDA(cuMulticastAddDevice(mc, rank));
    syncRanks();
    CUmemAllocationProp alloc{};
    alloc.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    alloc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    alloc.location.id = rank;
    alloc.requestedHandleTypes = fdType;
    Handle local;
    CUDA(cuMemCreate(&local, size, &alloc, 0));
    CUDA(cuMulticastBindMem(mc, 0, local, 0, size, 0));
    syncRanks();
    auto uc = mapBuffer(local, size, rank);
    auto multicast = mapBuffer(mc, size, rank);
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    void* src = nullptr;
    CUDA(cudaMalloc(&src, shard));
    void* dst = reinterpret_cast<void*>(multicast + rank * shard);
    std::vector<unsigned char> host(n * shard);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA(cudaMemcpyAsync(dst, src, shard, cudaMemcpyDeviceToDevice, stream));
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 10; ++i) {
        CUDA(cudaMemsetAsync(src, 1 + n * i + rank, shard, stream));
        CUDA(cudaMemsetAsync(reinterpret_cast<void*>(uc), 0, n * shard, stream));
        CUDA(cudaStreamSynchronize(stream));
        syncRanks();
        if (i < 5) CUDA(cudaMemcpyAsync(dst, src, shard, cudaMemcpyDeviceToDevice, stream));
        else CUDA(cudaGraphLaunch(exec, stream));
        CUDA(cudaStreamSynchronize(stream));
        syncRanks();
        CUDA(cudaMemcpy(host.data(), reinterpret_cast<void*>(uc), n * shard, cudaMemcpyDeviceToHost));
        for (int r = 0; r < n; ++r) {
            REQUIRE(std::all_of(host.begin() + r * shard, host.begin() + (r + 1) * shard,
                                [=](unsigned char c) { return c == 1 + n * i + r; }));
        }
        syncRanks();
    }
    std::printf("rank=%d verified eager=5 graph=5 bytes_per_copy=%zu\n", rank, shard);
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(src));
    for (auto ptr : {multicast, uc}) {
        CUDA(cuMemUnmap(ptr, size));
        CUDA(cuMemAddressFree(ptr, size));
    }
    CUDA(cuMulticastUnbind(mc, rank, 0, size));
    CUDA(cuMemRelease(local));
    CUDA(cuMemRelease(mc));
    syncRanks();
    if (rank == 0 && helper >= 0) barrier(helper);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 3 && !std::strcmp(argv[1], "--uuids")) {
        CUDA(cuInit(0));
        int count = 0;
        CUDA(cuDeviceGetCount(&count));
        int n = std::atoi(argv[2]);
        REQUIRE((n == 2 || n == 4) && count == n);
        for (int i = 0; i < n; ++i) std::printf("%s%s", i ? "," : "", gpuUuid(i).c_str());
        return 0;
    }
    if (argc >= 5 && !std::strcmp(argv[1], "worker")) {
        int rank = std::atoi(argv[2]), n = std::atoi(argv[3]);
        REQUIRE((n == 2 || n == 4) && rank >= 0 && rank < n && argc == 6 + (rank ? 1 : n - 1));
        std::vector<int> peers;
        for (int i = 6; i < argc; ++i) peers.push_back(std::atoi(argv[i]));
        run(rank, n, peers, std::atoi(argv[4]), argv[5]);
        return 0;
    }
    REQUIRE(argc == 2 || argc == 3);
    const std::string mode = argv[1];
    REQUIRE(mode == "A" || mode == "D" || mode == "A0" || mode == "E" || mode == "H1" || mode == "H2" || mode == "G" || mode == "R");
    const int n = argc == 3 ? std::atoi(argv[2]) : 2;
    REQUIRE(n == 2 || n == 4);
    bool separate = !std::strcmp(argv[1], "D");
    int peer[4][2], helper[2] = {-1, -1};
    for (int r = 1; r < n; ++r) REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, peer[r]) == 0);
    if (separate) REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, helper) == 0);
    for (int rank = 0; rank < n; ++rank) {
        std::vector<std::string> args{argv[0], "worker", std::to_string(rank), std::to_string(n),
                                      std::to_string(rank == 0 ? helper[0] : -1), argv[1]};
        for (int r = 1; r < n; ++r) {
            if (!rank || rank == r) args.push_back(std::to_string(peer[r][rank != 0]));
        }
        std::vector<char*> command;
        for (auto& a : args) command.push_back(a.data());
        command.push_back(nullptr);
        pid_t pid = fork();
        REQUIRE(pid >= 0);
        if (!pid) {
            for (int r = 1; r < n; ++r) {
                if (rank != 0) close(peer[r][0]);
                if (rank != r) close(peer[r][1]);
            }
            if (separate) {
                close(helper[1]);
                if (rank != 0) close(helper[0]);
            }
            configureWorker(mode, rank, n);
            execv(argv[0], command.data());
            _exit(127);
        }
    }
    for (int r = 1; r < n; ++r) {
        close(peer[r][0]);
        close(peer[r][1]);
    }
    if (separate) {
        close(helper[0]);
        run(-1, n, {}, helper[1], "D");
    }
    for (int i = 0; i < n; ++i) {
        int status;
        REQUIRE(wait(&status) > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
}
