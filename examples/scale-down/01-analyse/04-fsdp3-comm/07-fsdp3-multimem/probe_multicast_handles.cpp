// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Standalone two-GPU prerequisite check. No NCCL, MCore or allocator extension.
#include <cuda.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

static bool check(CUresult status, const char* operation) {
    const char *name = nullptr, *description = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &description);
    std::printf("  %s: %s (%d) %s\n", operation, name ? name : "unknown", status,
                description ? description : "");
    return status == CUDA_SUCCESS;
}

static bool probe(CUmemAllocationHandleType type) {
    const bool fabric = type == CU_MEM_HANDLE_TYPE_FABRIC;
    std::printf("type=%s\n", fabric ? "FABRIC" : "POSIX_FD");
    CUmulticastObjectProp prop{};
    prop.numDevices = 2;
    prop.handleTypes = type;
    prop.size = 64ULL << 20;
    size_t granularity = 0;
    if (!check(cuMulticastGetGranularity(&granularity, &prop, CU_MULTICAST_GRANULARITY_MINIMUM),
               "cuMulticastGetGranularity")) return false;
    prop.size = ((prop.size + granularity - 1) / granularity) * granularity;
    CUmemGenericAllocationHandle original = 0, imported = 0;
    if (!check(cuMulticastCreate(&original, &prop), "cuMulticastCreate")) return false;
    CUmemFabricHandle fh{};
    int fd = -1;
    void* out = fabric ? static_cast<void*>(&fh) : static_cast<void*>(&fd);
    bool ok = check(cuMemExportToShareableHandle(out, original, type, 0), "cuMemExportToShareableHandle");
    if (ok) {
        void* in = fabric ? out : reinterpret_cast<void*>(static_cast<uintptr_t>(fd));
        ok = check(cuMemImportFromShareableHandle(&imported, in, type), "cuMemImportFromShareableHandle");
        if (ok) {
            std::printf("  same_handle=%d\n", original == imported);
            ok = check(cuMemRelease(imported), "release imported");
        }
        if (!fabric) close(fd);
    }
    return check(cuMemRelease(original), "release original") && ok;
}

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const int rank = std::atoi(argv[1]);
    if (rank < 0 || rank >= 2) return EXIT_FAILURE;
    int count = 0;
    if (!check(cuInit(0), "cuInit") || !check(cuDeviceGetCount(&count), "cuDeviceGetCount") || count != 2)
        return EXIT_FAILURE;
    bool control = true, supported = true;
    {
        CUdevice dev;
        CUcontext ctx;
        int fabric = 0, mc = 0;
        if (!check(cuDeviceGet(&dev, rank), "cuDeviceGet") ||
            !check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain") ||
            !check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent") ||
            !check(cuDeviceGetAttribute(&fabric, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, dev), "fabric") ||
            !check(cuDeviceGetAttribute(&mc, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev), "multicast"))
            return EXIT_FAILURE;
        std::printf("device=%d fabric=%d multicast=%d\n", rank, fabric, mc);
        control &= probe(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
        supported &= probe(CU_MEM_HANDLE_TYPE_FABRIC);
        if (!check(cuDevicePrimaryCtxRelease(dev), "cuDevicePrimaryCtxRelease")) return EXIT_FAILURE;
    }
    std::printf("device=%d self_import posix=%d fabric=%d\n", rank, control, supported);
    return control ? (supported ? 0 : 2) : EXIT_FAILURE;
}
