// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// One process per host. Included inside the probe's anonymous namespace.
using Team = std::array<Rank, Local>;
int firstRank = 0;

void sync(Team& team) {
  for (int i=0; i<Local; ++i) {
    CUDA(cudaSetDevice(i));
    CUDA(cudaStreamSynchronize(team[i].stream));
  }
}

// Only the bootstrap ID uses the shared filesystem. The parent creates a
// fresh stage directory before any process is allowed to enter it.
void join(ncclComm_t* comms) {
  if constexpr (Local == N) {
    NCCL(ncclCommInitAll(comms, N, nullptr));
    return;
  }
  const char* dir = std::getenv("BITMAP_STAGE");
  const char* node = std::getenv("BITMAP_NODE");
  CHECK(dir && node);
  firstRank = std::stoi(node) * Local;
  CHECK(firstRank>=0 && firstRank+Local<=N);
  const auto path = std::string(dir) + "/comm.id";
  ncclUniqueId id;
  if (!firstRank) {
    NCCL(ncclGetUniqueId(&id));
    const auto tmp = path + ".tmp";
    FILE* out = std::fopen(tmp.c_str(), "wx");
    CHECK(out && std::fwrite(&id, sizeof(id), 1, out)==1);
    CHECK(!std::fclose(out) && !std::rename(tmp.c_str(), path.c_str()));
  } else {
    FILE* in = nullptr;
    for (int n=0; !in && n<1800; ++n) {
      in = std::fopen(path.c_str(), "rb");
      if (!in) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    CHECK(in && std::fread(&id, sizeof(id), 1, in)==1 && !std::fclose(in));
  }
  NCCL(ncclGroupStart());
  for (int i=0; i<Local; ++i) {
    CUDA(cudaSetDevice(i));
    NCCL(ncclCommInitRank(comms+i, N, id, firstRank+i));
  }
  NCCL(ncclGroupEnd());
  if (!firstRank) CHECK(!std::remove(path.c_str()));
}

// All workers signal their first tile into rank 0's memory. Each GPU must
// use its own mapping, even when another GPU has the same local ordinal.
struct Calibration {
  Control request;
  Ping ping[N];
};
constexpr size_t WindowBytes = Local==N ? 4096 : 4096 + sizeof(Calibration);
struct Trace {
  BitmapProbe probe;
  BitmapSweep sweep;
  float ms;
};
struct Transfers {
  Calibration* root[Local]{};
  Trace* buffer[Local]{};
  std::array<Trace,N> traces{};
} transfers;

void mapPeer(Rank& r, int i, Control*& control, Ping*& clock) {
  CHECK(r.dev.lsaSize == N && r.dev.rank == firstRank+i);
  if constexpr (Local != N) {
    void* root = nullptr;
    NCCL(ncclGetPeerDevicePointer(r.bitmapWindow, 4096, 0, &root));
    CHECK(root);
    transfers.root[i] = static_cast<Calibration*>(root);
    CUDA(cudaMalloc(&transfers.buffer[i], sizeof(Trace)*(N+1)));
    if (!i && !firstRank) {
      control = &transfers.root[0]->request;
      clock = transfers.root[0]->ping;
    }
  }
}

std::array<Ping,N> clocks(Team& team, Ping* p) {
  if (!firstRank) {
    CUDA(cudaSetDevice(0));
    CUDA(cudaMemsetAsync(p, 0, N*sizeof(Ping), team[0].stream));
    CUDA(cudaStreamSynchronize(team[0].stream));
  }
  if constexpr (Local != N) {
    // The all-reduce separates resets, data preparation and the previous
    // handshake from this one. It is outside both the AG and event timers.
    NCCL(ncclGroupStart());
    for (int i=0; i<Local; ++i) {
      CUDA(cudaSetDevice(i));
      auto& r = team[i];
      auto* b = reinterpret_cast<unsigned*>(transfers.buffer[i]);
      CUDA(cudaMemsetAsync(b, 0, sizeof(unsigned), r.stream));
      NCCL(ncclAllReduce(b, b, 1, ncclUint32, ncclSum, r.comm, r.stream));
    }
    NCCL(ncclGroupEnd());
    sync(team);
  }
  for (int i=0; i<Local; ++i) {
    const int rank = firstRank+i;
    if (!rank) continue;
    CUDA(cudaSetDevice(i));
    Ping* slot = Local==N ? p+rank : transfers.root[i]->ping+rank;
    echo<<<1,1,0,team[i].stream>>>(slot);
    CUDA(cudaGetLastError());
  }
  std::array<Ping,N> result{};
  if (!firstRank) {
    CUDA(cudaSetDevice(0));
    calibrate<<<N-1,1,0,team[0].stream>>>(p);
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpyAsync(result.data(),p,sizeof(result),cudaMemcpyDeviceToHost,team[0].stream));
  }
  sync(team);
  if (!firstRank) for (int i=1; i<N; ++i)
    CHECK(result[i].hi>result[i].lo && result[i].hi-result[i].lo<Timeout);
  return result;
}

// Collect device-local event durations and checkpoints after verification.
// Only rank 0 combines the raw timestamps with its two calibration envelopes.
void collect(Team& team, bool timed) {
  for (int i=0; i<Local; ++i) {
    CUDA(cudaSetDevice(i));
    auto& r=team[i];
    auto& t=transfers.traces[i];
    CUDA(cudaMemcpy(&t.probe,r.probe,sizeof(t.probe),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&t.sweep,r.sweep,sizeof(t.sweep),cudaMemcpyDeviceToHost));
    if (timed) CUDA(cudaEventElapsedTime(&t.ms,r.begin,r.end));
    if constexpr (Local != N)
      CUDA(cudaMemcpy(transfers.buffer[i],&t,sizeof(t),cudaMemcpyHostToDevice));
  }
  if constexpr (Local != N) {
    NCCL(ncclGroupStart());
    for (int i=0; i<Local; ++i) {
      CUDA(cudaSetDevice(i));
      auto* b=transfers.buffer[i];
      NCCL(ncclGather(b, b+1, sizeof(Trace), ncclUint8, 0, team[i].comm, team[i].stream));
    }
    NCCL(ncclGroupEnd());
    sync(team);
    if (!firstRank) {
      CUDA(cudaSetDevice(0));
      CUDA(cudaMemcpy(transfers.traces.data(),transfers.buffer[0]+1,N*sizeof(Trace),cudaMemcpyDeviceToHost));
    }
  }
}
