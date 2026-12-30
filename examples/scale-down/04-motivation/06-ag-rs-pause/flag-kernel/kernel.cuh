// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Included by the patched copy of latency.cu only.
extern "C" int ncclMultimemProbeUnroll();
static_assert(BITMAP_UNROLL == 8 && N == 4 && Bytes == (128ull << 20));
static_assert(CUDA_VERSION == 13000);

namespace {
void primePlaceholder(Rank& r, Control* device, int phase) {
  using Register = void (*)(uint64_t, uint64_t, uint64_t, unsigned);
  auto bind = reinterpret_cast<Register>(dlsym(RTLD_DEFAULT, "registerPauseEdges"));
  CHECK(bool(bind) == (phase != 0));
  const bool active = phase >= 2;
  const bool tail = phase == 3;
  CUDA(cudaSetDevice(0));
  CUDA(cudaMemsetAsync(device, 0, sizeof(Control), r.control));
  if (active) bind(uintptr_t(r.flag), uintptr_t(&device->on), uintptr_t(&device->off), unsigned(tail));
  if (tail) {
    // Exercise the same 32-thread binary with synthetic ready ACKs. Prove
    // publication before the placeholder, including a negative !stamp test.
    Control ready{};
    for (auto& ack : ready.ack) ack = 1;
    ready.jitter = 250000;
    CUDA(cudaMemcpyAsync(device, &ready, sizeof(ready), cudaMemcpyHostToDevice, r.control));
    for (bool stamp : {false, true}) {
      waitWorkers<<<1,32,0,r.control>>>(device,1,stamp,60,r.flag,SetPath::Stream);
      CUDA(cudaGetLastError());
      CUDA(cudaStreamSynchronize(r.control));
      Control check{};
      unsigned flag = 2;
      CUDA(cudaMemcpy(&check, device, sizeof(check), cudaMemcpyDeviceToHost));
      CUDA(cudaMemcpy(&flag, r.flag, sizeof(flag), cudaMemcpyDeviceToHost));
      CHECK(!check.error && !check.postWrite && !check.off.hits && !check.set[1]);
      CHECK(flag == unsigned(stamp) && check.on.hits == unsigned(stamp));
      if (stamp) CHECK(check.set[0] && check.set[0]<=check.on.before && check.on.before<=check.on.after);
      else CHECK(!check.set[0] && !check.on.before && !check.on.after);
      std::fprintf(stderr, "WAIT_EXIT_VERIFIED stamp=%d flag=%u set=%u\n", int(stamp), flag, check.on.hits);
    }
  }
  // Complete first-use instrumentation before any measured communication.
  pausePlaceholder<<<1,1,0,r.control>>>(&device->set[1], &device->clear[0]);
  CUDA(cudaGetLastError());
  CUDA(cudaStreamSynchronize(r.control));
  Control c{};
  unsigned flag = 1;
  CUDA(cudaMemcpy(&c, device, sizeof(c), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(&flag, r.flag, sizeof(flag), cudaMemcpyDeviceToHost));
  CHECK(!flag && c.set[1] && c.set[1]+500000<=c.clear[0]);
  CHECK(c.on.hits == unsigned(active) && c.off.hits == unsigned(active));
  if (active) CHECK(c.on.before && c.on.before<=c.on.after && c.on.after<=c.set[1] &&
                    c.clear[0]<=c.off.before && c.off.before<=c.off.after);
  std::printf("PLACEHOLDER_VERIFIED phase=%d set=%u clear=%u\n", phase, c.on.hits, c.off.hits);
}

void kernelSweep(Team& team, Control* control, Ping* clock, FILE* events, FILE* flags,
                 int ctas, const std::string& root, int phase) {
  CHECK(ctas == 4 && ncclMultimemProbeUnroll() == 8 && phase >= 0 && phase <= 3);
  const SweepCase shared{ctas, 15, BitmapRoute::Controller, true};
  const Policy mode{"shared15-v5", 0, false, BitmapRead::VolatileNoFence, false, false, true, true};
  primePlaceholder(team[0], control, phase);
  FILE* plan = std::fopen((root + "plan.txt").c_str(), "r");
  CHECK(plan);
  struct Point { unsigned path, cycles; int repeat; unsigned jitter, seed; };
  Point p{};
  bool warmed[7]{};
  int fields;
  auto run = [&](int rep) {
    for (bool timed : {true, false})
      trial(team, control, clock, timed ? events : flags, rep, false, p.cycles,
            mode, p.jitter, p.seed, false, timed, &shared, SetPath(p.path));
  };
  while ((fields = std::fscanf(plan, "%u %u %d %u %u", &p.path, &p.cycles, &p.repeat, &p.jitter, &p.seed)) == 5) {
    CHECK(p.repeat >= 0 && p.jitter >= 250000 && p.jitter <= 300000);
    CHECK(p.cycles == 0 || p.cycles == 768 || p.cycles == 512 || p.cycles == 576);
    CHECK((phase == 0 && (p.path == 0 || p.path == 2 || p.path == 3 || p.path == 4)) ||
          (phase == 1 && p.path == 4) || (phase == 2 && p.path == 5) || (phase == 3 && p.path == 6));
    if (!warmed[p.path]) { run(-1); warmed[p.path] = true; }
    run(p.repeat);
    std::printf("VERIFIED phase=%d path=%u cycles=%u repeat=%d\n", phase, p.path, p.cycles, p.repeat);
  }
  CHECK(fields == EOF && std::feof(plan) && warmed[phase < 2 ? 4 : phase+3]);
  CHECK(!std::fclose(plan));
}
}  // namespace
