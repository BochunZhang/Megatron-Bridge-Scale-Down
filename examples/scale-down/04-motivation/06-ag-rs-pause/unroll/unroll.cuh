// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// This header is included by the private build copy of latency.cu.
extern "C" int ncclMultimemProbeUnroll();
static_assert(BITMAP_UNROLL == 1 || BITMAP_UNROLL == 2 || BITMAP_UNROLL == 4 || BITMAP_UNROLL == 8);
static_assert(Bytes % (512 * BITMAP_UNROLL) == 0);

namespace {
void unrollSweep(Team& team, Control* control, Ping* clock, FILE* events, FILE* flags,
                 int ctas, const std::string& root, int capture) {
  CHECK(ncclMultimemProbeUnroll() == BITMAP_UNROLL && (capture == -1 || capture == 0));
  const SweepCase shared{ctas, 15, BitmapRoute::Controller, true};
  const Policy mode{"shared15-v5", 0, false, BitmapRead::VolatileNoFence, false, false, true, true};
  FILE* plan = std::fopen((root + "plan.txt").c_str(), "r");
  CHECK(plan);
  struct Point { int rs; unsigned cycles; int repeat; unsigned jitter, seed; };
  std::vector<Point> points;
  Point q{};
  int fields;
  while ((fields = std::fscanf(plan, "%d %u %d %u %u", &q.rs, &q.cycles, &q.repeat, &q.jitter, &q.seed)) == 5) {
    CHECK((q.rs == 0 || q.rs == 1) && q.repeat >= 0 && q.cycles <= 65536);
    points.push_back(q);
  }
  CHECK(fields == EOF && std::feof(plan) && !points.empty());
  CHECK(!std::fclose(plan));
  auto run = [&](const Point& p, int rep, bool timed) {
    trial(team, control, clock, timed ? events : flags, rep, p.rs, p.cycles,
          mode, p.jitter, p.seed, false, timed, &shared);
  };
  for (int op : {0, 1}) {
    auto first = std::find_if(points.begin(), points.end(), [op](const Point& p) { return p.rs == op; });
    if (first == points.end()) continue;
    run(*first, -1, true);
    run(*first, -1, false);
  }
  if (capture == 0) { CUDA(cudaSetDevice(0)); CUDA(cudaProfilerStart()); }
  for (const auto& p : points) {
    if (capture < 0) run(p, p.repeat, true);
    run(p, p.repeat, false);
    std::printf("VERIFIED u=%d cta=%d rs=%d cycles=%u repeat=%d\n",
                BITMAP_UNROLL, ctas, p.rs, p.cycles, p.repeat);
  }
  if (capture == 0) {
    // Keep the last scored range off the capture boundary. No CSV rows for these two guards.
    run(points.back(), -1, false);
    run(points.front(), -1, false);
    CUDA(cudaSetDevice(0));
    CUDA(cudaProfilerStop());
  }
}
}  // namespace
