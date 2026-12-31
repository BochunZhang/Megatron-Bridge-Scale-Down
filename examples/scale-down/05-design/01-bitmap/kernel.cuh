// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Included by bitmap.cu after the shared AG helpers.
extern "C" int ncclMultimemProbeUnroll();
static_assert(BITMAP_UNROLL == 8 && Bytes == (128ull << 20));
static_assert(CUDA_VERSION == 13000);

namespace {
void primePlaceholder(Rank& r, Control* device, int phase) {
  using Register = void (*)(uint64_t, uint64_t, uint64_t, unsigned);
  auto bind = reinterpret_cast<Register>(dlsym(RTLD_DEFAULT, "registerPauseEdges"));
  CHECK(bool(bind) == (phase != 0));
  const bool active = phase > 0;
  const bool tail = phase == 2;
  const int workers=modelCtas[0]*15;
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
      waitWorkers<<<1,32,0,r.control>>>(device,1,stamp,workers,r.flag,SetPath::Stream);
      CUDA(cudaGetLastError());
      CUDA(cudaStreamSynchronize(r.control));
      Control check{};
      unsigned flag = 2;
      CUDA(cudaMemcpy(&check, device, sizeof(check), cudaMemcpyDeviceToHost));
      CUDA(cudaMemcpy(&flag, r.flag, sizeof(flag), cudaMemcpyDeviceToHost));
      CHECK(!check.error && !check.off.hits && !check.set[1]);
      CHECK(flag == unsigned(stamp) && check.on.hits == unsigned(stamp));
      if (stamp) CHECK(check.set[0] && check.set[0]<=check.on.before && check.on.before<=check.on.after);
      else CHECK(!check.set[0] && !check.on.before && !check.on.after);
      std::fprintf(stderr, "WAIT_EXIT_VERIFIED stamp=%d flag=%u set=%u\n", int(stamp), flag, check.on.hits);
    }
  }
  // Complete first-use instrumentation before any measured communication.
  pausePlaceholder<<<1,1,0,r.control>>>(&device->set[1], &device->clear[0]);
  CUDA(cudaGetLastError());
  afterForeground<<<1,1,0,r.control>>>(device,r.flag,false);
  CUDA(cudaGetLastError());
  CUDA(cudaStreamSynchronize(r.control));
  Control c{};
  unsigned flag = 1;
  CUDA(cudaMemcpy(&c, device, sizeof(c), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(&flag, r.flag, sizeof(flag), cudaMemcpyDeviceToHost));
  CHECK(!flag && c.set[1] && c.set[1]+500000<=c.clear[0]);
  CHECK(c.on.hits == unsigned(active) && c.off.hits == unsigned(active));
  if (active) CHECK(c.on.before && c.on.before<=c.on.after && c.on.after<=c.set[1] &&
                    c.clear[0]<=c.off.before && c.off.before<=c.off.after && c.off.after<=c.successor);
  std::printf("PLACEHOLDER_VERIFIED phase=%d set=%u clear=%u\n", phase, c.on.hits, c.off.hits);
}

void kernelSweep(Team& team, Control* control, Ping* clock, FILE* events, FILE* flags,
                 const std::string& root, int phase) {
  CHECK(ncclMultimemProbeUnroll()==8 && phase>=0 && phase<=2);
  if(!firstRank) primePlaceholder(team[0],control,phase);
  FILE* plan=std::fopen((root+"plan.txt").c_str(),"r");
  CHECK(plan);
  Layout current{};
  bool warmed[5]{};
  unsigned path,jitter,seed;
  int repeat,fields;
  Layout next{};
  while((fields=std::fscanf(plan,"%d %d %d %u %d %u %u",&next.rs,&next.ctas,&next.warps,
                            &path,&repeat,&jitter,&seed))==7) {
    CHECK(next.rs==0 || next.rs==1);
    CHECK(next.ctas==modelCtas[next.rs] && next.warps>=4 && next.warps<=16 && !(next.warps%4));
    CHECK(repeat>=0 && repeat<32 && jitter>=(N==2?50000:250000) && jitter<=(N==2?60000:300000));
    CHECK((phase==0 && path<=2) || (phase==1 && path==3) || (phase==2 && path==4));
    if(current.rs!=next.rs || current.warps!=next.warps) {
      current=next;
      for(int i=0;i<Local;i++) {
        CUDA(cudaSetDevice(i));
        capture(team[i],current);
      }
      for(auto& done:warmed) done=false;
    }
    auto run=[&](int rep) {
      for(bool timed:{true,false})
        trial(team,control,clock,timed?events:flags,rep,current,jitter,seed,timed,SetPath(path));
    };
    if(!warmed[path]) { run(-1); warmed[path]=true; }
    run(repeat);
    std::printf("VERIFIED phase=%d op=%s ctas=%d warps=%d path=%u cycles=0 repeat=%d\n",
                phase,current.op(),current.ctas,current.warps,path,repeat);
  }
  CHECK(fields==EOF && std::feof(plan) && current.warps);
  CHECK(!std::fclose(plan));
}
}  // namespace
