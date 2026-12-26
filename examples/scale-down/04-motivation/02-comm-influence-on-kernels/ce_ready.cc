// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char* reason = nullptr;
    cuGetErrorString(status, &reason);
    throw std::runtime_error(reason ? reason : "CE graph dependency failed");
}

// V4 captures ready sync -> multicast copies -> complete sync. Fork compute
// at the predecessor of the first chunk, preserving the original completion chain.
// A wait on the NCCL stream itself here would serialize the entire experiment.
void waitReady(uintptr_t compute, uintptr_t source, size_t bytes, size_t granularity) {
    auto stream = reinterpret_cast<CUstream>(compute);
    CUstreamCaptureStatus status;
    CUgraph graph = nullptr;
    check(cuStreamGetCaptureInfo_v3(stream, &status, nullptr, &graph, nullptr, nullptr, nullptr));
    if (status != CU_STREAM_CAPTURE_STATUS_ACTIVE || !graph)
        throw std::runtime_error("CE ready edge requires active CUDA graph capture");

    size_t count = 0;
    check(cuGraphGetNodes(graph, nullptr, &count));
    std::vector<CUgraphNode> nodes(count);
    check(cuGraphGetNodes(graph, nodes.data(), &count));
    const size_t chunk = granularity ? granularity : bytes;
    std::vector<CUgraphNode> copies((bytes + chunk - 1) / chunk);
    size_t barriers = 0;
    for (auto node : nodes) {
        CUgraphNodeType type;
        check(cuGraphNodeGetType(node, &type));
        if (type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) ++barriers;
        if (type != CU_GRAPH_NODE_TYPE_MEMCPY) continue;
        CUDA_MEMCPY3D params{};
        check(cuGraphMemcpyNodeGetParams(node, &params));
        // Node enumeration is unordered. The two sync writes have an independent source.
        if (params.srcDevice < source || params.srcDevice >= source + bytes) continue;
        const size_t offset = params.srcDevice - source;
        if (offset % chunk || params.WidthInBytes != std::min(chunk, bytes - offset) || copies[offset / chunk])
            throw std::runtime_error("Invalid V4 CE multicast chunk");
        copies[offset / chunk] = node;
    }
    if (barriers != 2 || std::find(copies.begin(), copies.end(), nullptr) != copies.end())
        throw std::runtime_error("Expected all V4 CE chunks and only ready/complete barriers");
    CUgraphNode parents[2]{};
    count = 2;
    check(cuGraphNodeGetDependencies_v2(copies.front(), parents, nullptr, &count));
    if (count != 1) throw std::runtime_error("Expected one CE ready dependency");
    CUgraphNodeType type;
    check(cuGraphNodeGetType(parents[0], &type));
    if (type != CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) throw std::runtime_error("Missing CE ready barrier");
    check(cuStreamUpdateCaptureDependencies_v2(stream, parents, nullptr, 1, CU_STREAM_ADD_CAPTURE_DEPENDENCIES));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("wait_ready", &waitReady);
}
