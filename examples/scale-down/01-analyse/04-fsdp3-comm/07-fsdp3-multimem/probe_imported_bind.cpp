// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Run each case in fresh processes. Test an imported or a locally owned allocation.
// Use a single two-device team in the client to isolate driver bind behavior.
#include "multicast_ipc.h"

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    REQUIRE(argc == 3);
    const bool imported = !std::strcmp(argv[1], "import");
    const bool address = !std::strcmp(argv[2], "addr");
    int pair[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    auto child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        close(pair[0]);
        CUDA(cudaSetDevice(0));
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
        prop.requestedHandleTypes = fdType;
        Handle backing;
        CUDA(cuMemCreate(&backing, shard, &prop, 0));
        int fd;
        CUDA(cuMemExportToShareableHandle(&fd, backing, fdType, 0));
        passFd(pair[1], fd);
        close(fd);
        barrier(pair[1]);
        CUDA(cuMemRelease(backing));
        return 0;
    }
    close(pair[1]);
    int fd = passFd(pair[0]);
    configureWorker("G", 0, 2);
    CUDA(cudaSetDevice(1));
    REQUIRE(gpuUuid(1) == std::getenv("CREATOR_EXPECTED_UUID"));
    CUmulticastObjectProp mcProp{};
    mcProp.numDevices = 2;
    mcProp.handleTypes = fdType;
    mcProp.size = shard;
    Handle mc, mem;
    CUDA(cuMulticastCreate(&mc, &mcProp));
    CUDA(cuMulticastAddDevice(mc, 0));
    CUDA(cuMulticastAddDevice(mc, 1));
    if (imported) {
        CUDA(cuMemImportFromShareableHandle(&mem, reinterpret_cast<void*>(uintptr_t(fd)), fdType));
    } else {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, 1};
        prop.requestedHandleTypes = fdType;
        CUDA(cuMemCreate(&mem, shard, &prop, 0));
    }
    close(fd);
    auto ptr = mapBuffer(mem, shard, 1);
    CUresult result = address ? cuMulticastBindAddr(mc, 0, ptr, shard, 0)
                              : cuMulticastBindMem(mc, 0, mem, 0, shard, 0);
    const char* status = nullptr;
    cuGetErrorName(result, &status);
    std::printf("allocation=%s binding=%s result=%d %s\n", argv[1], argv[2], result, status);
    if (result == CUDA_SUCCESS) CUDA(cuMulticastUnbind(mc, 1, 0, shard));
    CUDA(cuMemUnmap(ptr, shard));
    CUDA(cuMemAddressFree(ptr, shard));
    CUDA(cuMemRelease(mem));
    CUDA(cuMemRelease(mc));
    barrier(pair[0]);
    int rc;
    REQUIRE(waitpid(child, &rc, 0) == child && WIFEXITED(rc) && !WEXITSTATUS(rc));
    return !imported && result != CUDA_SUCCESS;
}
