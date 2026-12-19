// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Single-node, one training process per device. Communicator A owns RS.
// The companion for persistent NCCL v4 creates B with the proxy as rank 0.
#include "multicast_ipc.h"
#include <nccl.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <signal.h>
#include <map>

extern "C" ncclResult_t ncclMultimemCeAllGather(const void*, void*, size_t, size_t, ncclComm_t, cudaStream_t);
#define NCCL(call) do { auto rc = (call); if (rc != ncclSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, ncclGetErrorString(rc)); std::abort(); } } while (0)

namespace {
enum Op { Init, MapInput, Allocate, Gather, Begin, End, Replay, Close };
struct Message {
    Op op;
    uintptr_t src = 0, dst = 0;
    size_t bytes = 0, chunk = 0;
};
template<class T> void sendValue(int sock, const T& value) {
    REQUIRE(send(sock, &value, sizeof(value), MSG_NOSIGNAL) == sizeof(value));
}
template<class T> T receiveValue(int sock) {
    T value;
    REQUIRE(recv(sock, &value, sizeof(value), MSG_WAITALL) == sizeof(value));
    return value;
}
// Source: training-owned VMM allocation, read by P0, never
// registered in B. Destination: allocated and registered by its B participant.
// T0 maps P0's FD into its own VA and gives Megatron a non-owning tensor view.
struct Segment {
    uintptr_t key;  // training VA
    size_t bytes;
    CUdeviceptr ptr;  // local VA
    Handle handle;
    ncclWindow_t window;
    bool output;
};
struct Session {
    int n, rank, socket = -1;
    pid_t child = -1;
    ncclComm_t comm = nullptr;
    CUdeviceptr flags = 0;
    cudaStream_t stream = nullptr;
    std::vector<Segment> segments;

    Segment* lookup(uintptr_t key, size_t length, bool output) {
        for (auto& s : segments)
            if (s.output == output && key >= s.key && length <= s.bytes && key - s.key <= s.bytes - length)
                return &s;
        return nullptr;
    }
    Segment makeOutput(size_t bytes) {
        void* ptr;
        NCCL(ncclMemAlloc(&ptr, bytes));
        ncclWindow_t window = nullptr;
        NCCL(ncclCommWindowRegister(comm, ptr, bytes, &window, NCCL_WIN_COLL_SYMMETRIC));
        REQUIRE(window != nullptr);
        return {(uintptr_t)ptr, bytes, (CUdeviceptr)ptr, 0, window, true};
    }
    void ensureInput(uintptr_t key, size_t length, bool capturing) {
        if (rank || lookup(key, length, false)) return;
        REQUIRE(!capturing);
        CUdeviceptr base;
        size_t bytes;
        CUDA(cuMemGetAddressRange(&base, &bytes, key));
        REQUIRE(key >= base && length <= bytes && key - base <= bytes - length);
        Handle handle;
        CUDA(cuMemRetainAllocationHandle(&handle, (void*)base));
        int fd;
        CUDA(cuMemExportToShareableHandle(&fd, handle, fdType, 0));
        sendValue(socket, Message{MapInput, base, 0, bytes});
        passFd(socket, fd);
        close(fd);
        segments.push_back({base, bytes, base, handle, nullptr, false});
    }
    void release() {
        for (auto& s : segments) {
            if (s.window) {
                NCCL(ncclCommWindowDeregister(comm, s.window));
                NCCL(ncclMemFree((void*)s.ptr));
            } else {
                // T0 imports outputs, P0 imports inputs. T0 only retains the original input.
                if (s.output || comm) {
                    CUDA(cuMemUnmap(s.ptr, s.bytes));
                    CUDA(cuMemAddressFree(s.ptr, s.bytes));
                }
                CUDA(cuMemRelease(s.handle));
            }
        }
        if (comm) NCCL(ncclCommDestroy(comm));
    }
};
constexpr size_t controlBytes = 2 << 20;
constexpr size_t doneOffset = 128;
void publish(cudaStream_t stream, CUdeviceptr addr) {
    CUstreamBatchMemOpParams op{};
    op.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    op.writeValue.address = addr;
    op.writeValue.value = 1;
    CUDA(cuStreamBatchMemOp(stream, 1, &op, 0));
}
void consume(cudaStream_t stream, CUdeviceptr addr) {
    CUstreamBatchMemOpParams ops[2]{};
    ops[0].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    ops[0].waitValue.address = addr;
    ops[0].waitValue.value = 1;
    ops[0].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    ops[1].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    ops[1].writeValue.address = addr;
    ops[1].writeValue.value = 0;
    CUDA(cuStreamBatchMemOp(stream, 2, ops, 0));
}
Handle importFd(int socket) {
    int fd = passFd(socket);
    Handle handle;
    CUDA(cuMemImportFromShareableHandle(&handle, reinterpret_cast<void*>(uintptr_t(fd)), fdType));
    close(fd);
    return handle;
}
} // namespace

#ifdef PROXY_SERVER
int main() {
    REQUIRE(prctl(PR_SET_PDEATHSIG, SIGTERM) == 0 && getppid() > 1);
    auto init = receiveValue<Message>(0);
    REQUIRE(init.op == Init);
    Session s{int(init.bytes), 0, 0};
    auto id = receiveValue<ncclUniqueId>(0);
    CUDA(cudaSetDevice(1));
    REQUIRE(gpuUuid(1) == std::getenv("CREATOR_EXPECTED_UUID"));
    std::fprintf(stderr, "CE_PROXY pid=%d logical=1 uuid=%s ranks=%d\n", getpid(), gpuUuid(1).c_str(), s.n);
    NCCL(ncclCommInitRank(&s.comm, s.n, id, 0));
    Handle control = importFd(0);
    s.flags = mapBuffer(control, controlBytes, 1);
    CUDA(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    std::map<uintptr_t, cudaGraphExec_t> graphs;
    sendValue(0, Init);
    while (true) {
        auto m = receiveValue<Message>(0);
        if (m.op == Close) break;
        if (m.op == MapInput) {
            Handle h = importFd(0);
            s.segments.push_back({m.src, m.bytes, mapBuffer(h, m.bytes, 1), h, nullptr, false});
        } else if (m.op == Allocate) {
            auto output = s.makeOutput(m.bytes);
            CUdeviceptr base;
            size_t mapped;
            CUDA(cuMemGetAddressRange(&base, &mapped, output.ptr));
            REQUIRE(base == output.ptr && mapped >= output.bytes);
            Handle h;
            CUDA(cuMemRetainAllocationHandle(&h, (void*)base));
            int fd;
            CUDA(cuMemExportToShareableHandle(&fd, h, fdType, 0));
            sendValue(0, mapped);
            passFd(0, fd);
            close(fd);
            CUDA(cuMemRelease(h));
            output.key = receiveValue<uintptr_t>(0);
            s.segments.push_back(output);
            std::fprintf(stderr, "CE_PROXY owned output bytes=%zu mapped=%zu\n", output.bytes, mapped);
        } else if (m.op == Begin) {
            CUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal));
        } else if (m.op == End) {
            cudaGraph_t g;
            CUDA(cudaStreamEndCapture(s.stream, &g));
            auto& exec = graphs[m.src];
            if (exec) CUDA(cudaGraphExecDestroy(exec));
            CUDA(cudaGraphInstantiate(&exec, g, 0));
            CUDA(cudaGraphDestroy(g));
            std::fprintf(stderr, "CE_PROXY graph=%lu registered_segments=%zu\n", m.src, s.segments.size());
            sendValue(0, End);
        } else if (m.op == Replay) {
            REQUIRE(graphs.count(m.src));
            CUDA(cudaGraphLaunch(graphs.at(m.src), s.stream));
            // Diagnostic only. Drain the child graph before blocking on its
            // socket so CUPTI can collect completed work before capture stops.
            // The parent launches independently and never waits for this call.
            if (std::getenv("FSDP3_CE_TRACE_FLUSH")) CUDA(cudaStreamSynchronize(s.stream));
        } else {
            REQUIRE(m.op == Gather);
            auto src = s.lookup(m.src, m.bytes, false);
            auto dst = s.lookup(m.dst, m.bytes * s.n, true);
            REQUIRE(src && dst);
            consume(s.stream, s.flags);
            NCCL(ncclMultimemCeAllGather((void*)(src->ptr + (m.src - src->key)),
                                         (void*)(dst->ptr + (m.dst - dst->key)), m.bytes, m.chunk, s.comm, s.stream));
            publish(s.stream, s.flags + doneOffset);
        }
    }
    CUDA(cudaStreamSynchronize(s.stream));
    for (auto& g : graphs) CUDA(cudaGraphExecDestroy(g.second));
    CUDA(cudaStreamDestroy(s.stream));
    s.release();
    CUDA(cuMemUnmap(s.flags, controlBytes));
    CUDA(cuMemAddressFree(s.flags, controlBytes));
    CUDA(cuMemRelease(control));
    return 0;
}
#else
extern "C" void* ncclCeProxyCreate(int n, int rank, const ncclUniqueId* id, const char* executable) {
    int dev;
    CUDA(cudaGetDevice(&dev));
    REQUIRE(dev == rank && (n == 4 || n == 8));
    auto s = new Session{n, rank};
    if (rank) {
        NCCL(ncclCommInitRank(&s->comm, n, *id, rank));
        return s;
    }
    // Pass only GPUs already visible to this worker, with ordinal 0 and 1 exchanged.
    std::string visible = "CUDA_VISIBLE_DEVICES=" + gpuUuid(1) + "," + gpuUuid(0);
    for (int i = 2; i < n; ++i) visible += "," + gpuUuid(i);
    std::string expected = "CREATOR_EXPECTED_UUID=" + gpuUuid(0);
    std::vector<char*> env;
    for (char** p = environ; *p; ++p)
        if (std::strncmp(*p, "CUDA_VISIBLE_DEVICES=", 21) && std::strncmp(*p, "CREATOR_EXPECTED_UUID=", 22))
            env.push_back(*p);
    env.insert(env.end(), {visible.data(), expected.data(), nullptr});
    int pair[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) == 0);
    posix_spawn_file_actions_t action;
    REQUIRE(posix_spawn_file_actions_init(&action) == 0);
    REQUIRE(posix_spawn_file_actions_adddup2(&action, pair[1], 0) == 0);
    char* argv[] = {const_cast<char*>(executable), nullptr};
    REQUIRE(posix_spawn(&s->child, executable, &action, nullptr, argv, env.data()) == 0);
    posix_spawn_file_actions_destroy(&action);
    close(pair[1]);
    s->socket = pair[0];
    std::fprintf(stderr, "CE_TRAIN pid=%d logical=0 uuid=%s proxy=%d\n", getpid(), gpuUuid(0).c_str(), s->child);
    sendValue(s->socket, Message{Init, 0, 0, size_t(n)});
    sendValue(s->socket, *id);
    void* buffer;
    NCCL(ncclMemAlloc(&buffer, controlBytes));
    s->flags = (CUdeviceptr)buffer;
    CUDA(cudaMemset(buffer, 0, 256));
    CUDA(cudaDeviceSynchronize());
    Handle h;
    CUDA(cuMemRetainAllocationHandle(&h, buffer));
    int fd;
    CUDA(cuMemExportToShareableHandle(&fd, h, fdType, 0));
    passFd(s->socket, fd);
    close(fd);
    CUDA(cuMemRelease(h));
    REQUIRE(receiveValue<Op>(s->socket) == Init);
    return s;
}

// Collective on B during warm-up. The returned address is valid for the session lifetime.
extern "C" void* ncclCeProxyAllocate(Session* s, size_t bytes) {
    REQUIRE(bytes > 0);
    if (s->rank) {
        auto output = s->makeOutput(bytes);
        s->segments.push_back(output);
        return (void*)output.ptr;
    }
    sendValue(s->socket, Message{Allocate, 0, 0, bytes});
    auto mapped = receiveValue<size_t>(s->socket);
    REQUIRE(mapped >= bytes);
    Handle h = importFd(s->socket);
    auto ptr = mapBuffer(h, mapped, 0);
    s->segments.push_back({ptr, mapped, ptr, h, nullptr, true});
    sendValue(s->socket, (uintptr_t)ptr);
    return (void*)ptr;
}

extern "C" void ncclCeProxyGather(Session* s, uintptr_t src, uintptr_t dst, size_t bytes, size_t chunk,
                                  cudaStream_t stream, bool capturing) {
    REQUIRE(!s->stream || s->stream == stream);
    s->stream = stream;
    REQUIRE(s->lookup(dst, bytes * s->n, true));
    s->ensureInput(src, bytes, capturing);
    if (s->rank) {
        NCCL(ncclMultimemCeAllGather((void*)src, (void*)dst, bytes, chunk, s->comm, stream));
    } else {
        sendValue(s->socket, Message{Gather, src, dst, bytes, chunk});
        publish(stream, s->flags);
        consume(stream, s->flags + doneOffset);
    }
}
extern "C" void ncclCeProxyGraph(Session* s, int action, uintptr_t key) {
    if (s->rank) return;
    Op op = action == 0 ? Begin : action == 1 ? End : Replay;
    sendValue(s->socket, Message{op, key});
    if (op == End) REQUIRE(receiveValue<Op>(s->socket) == End);
}
extern "C" void ncclCeProxyDestroy(Session* s) {
    CUDA(cudaDeviceSynchronize());
    if (!s->rank) {
        sendValue(s->socket, Message{Close});
        close(s->socket);
        int status;
        REQUIRE(waitpid(s->child, &status, 0) == s->child && WIFEXITED(status) && !WEXITSTATUS(status));
        NCCL(ncclMemFree((void*)s->flags));
    }
    s->release();
    delete s;
}
#endif
