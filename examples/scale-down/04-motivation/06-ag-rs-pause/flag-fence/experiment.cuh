// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Included only in the isolated GB200 latency.cu build.
extern "C" int ncclMultimemProbeUnroll();
static_assert(BITMAP_UNROLL == 8 && N == 4 && Bytes == (128ull << 20));
static_assert(CUDA_VERSION == 13000);

namespace {
void fenceSweep(Team& team, Control* control, Ping* clock, FILE* events, FILE* flags,
                int ctas, const std::string& root, int phase) {
  CHECK(ctas == 4 && ncclMultimemProbeUnroll() == 8 && phase >= -2 && phase <= 0);
  const SweepCase shared{ctas, 15, BitmapRoute::Controller, true};
  const Policy mode{"shared15-v5", 0, false, BitmapRead::VolatileNoFence, false, false, true, true};
  const bool diagnostic = phase == -2, capture = phase == 0;
  FILE* plan = std::fopen((root + "plan.txt").c_str(), "r");
  CHECK(plan);
  struct Point { int path; unsigned cycles; int repeat; unsigned jitter, seed; };
  std::vector<Point> points;
  Point q{};
  int fields;
  while ((fields = std::fscanf(plan, "%d %u %d %u %u", &q.path, &q.cycles, &q.repeat, &q.jitter, &q.seed)) == 5) {
    CHECK(q.path >= 0 && q.path <= 2 && q.repeat >= 0 && q.jitter >= 250000 && q.jitter <= 300000);
    CHECK(q.cycles == 0 || q.cycles == 768 || q.cycles == 512 || q.cycles == 576);
    CHECK(!diagnostic || (!q.path && !q.cycles));
    points.push_back(q);
  }
  CHECK(fields == EOF && std::feof(plan) && !points.empty());
  CHECK(!std::fclose(plan));
  auto run = [&](Point p, int rep, bool timed, Bracket bracket=Bracket::None) {
    trial(team, control, clock, timed ? events : flags, rep, false, p.cycles,
          mode, p.jitter, p.seed, false, timed, &shared, SetPath(p.path), bracket);
  };
  for (int path : {0, 1, 2}) {
    auto warm = points.front();
    warm.path = path;
    run(warm, -1, true);
    run(warm, -1, false);
  }
  FILE* costs = nullptr;
  if (diagnostic) {
    costs = std::fopen((root + "brackets.csv").c_str(), "wx");
    CHECK(costs);
    std::fputs("repeat,loaded,write,elapsed_us\n", costs);
  }
  if (capture) { CUDA(cudaSetDevice(0)); CUDA(cudaProfilerStart()); }
  for (const auto& p : points) {
    if (!diagnostic) {
      if (!capture) run(p, p.repeat, true);
      run(p, p.repeat, false);
    } else {
      // Counterbalance load and event order. Read only after the replay has completed.
      Rank& r = team[0];
      for (int j=0; j<2; ++j) for (int k=0; k<2; ++k) {
        const bool loaded = (p.repeat + j) % 2;
        const bool write = (p.repeat / 2 + k) % 2;
        const auto bracket = write ? Bracket::Write : Bracket::Empty;
        CUDA(cudaSetDevice(0));
        if (loaded) {
          run(p, 2*p.repeat + int(write), false, bracket);
          CUDA(cudaSetDevice(0));
        } else {
          Control idle{};
          idle.jitter = p.jitter;
          for (auto& a : idle.ack) a = 1;
          CUDA(cudaMemcpy(control, &idle, sizeof(idle), cudaMemcpyHostToDevice));
          requestPause(r, control, 60, SetPath::Stream, bracket);
          CUDA(cudaMemcpy(&idle, control, sizeof(idle), cudaMemcpyDeviceToHost));
          unsigned flag=1;
          CUDA(cudaMemcpy(&flag, r.flag, sizeof(flag), cudaMemcpyDeviceToHost));
          CHECK(!idle.error && idle.set[0] && !flag && idle.clear[0] >= idle.set[1]+500000);
        }
        float ms=0;
        CUDA(cudaEventElapsedTime(&ms, r.begin, r.end));
        CHECK(ms>=0);
        std::fprintf(costs, "%d,%d,%d,%.9g\n", p.repeat, int(loaded), int(write), 1000.0*ms);
      }
    }
    std::printf("VERIFIED path=%d cycles=%u repeat=%d\n", p.path, p.cycles, p.repeat);
  }
  if (costs) CHECK(!std::fclose(costs));
  if (capture) {
    run(points.back(), -1, false);
    run(points.front(), -1, false);
    CUDA(cudaSetDevice(0));
    CUDA(cudaProfilerStop());
  }
}
}  // namespace
