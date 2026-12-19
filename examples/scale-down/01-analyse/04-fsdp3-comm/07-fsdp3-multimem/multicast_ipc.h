// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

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
