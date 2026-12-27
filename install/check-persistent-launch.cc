// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

// Exercise the actual host launch builder without creating a CUDA context.
#include "multimem_launch.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>

int main() {
  unsigned cases = 0;
  for (int cc : {90, 100}) {
    for (int driver : {12000, 12030, 13000}) {
      for (unsigned flags = 0; flags < 64; ++flags) {
        const int domain = flags & 1;
        const bool spread = flags & 2, pdl = flags & 4, qos = flags & 8, eager = flags & 16;
        const int nvlink = (flags >> 5) & 1;
        const int blocks = cc == 100 ? 12 : 4;
        const MultimemLaunchPolicy policy{cc, nvlink, qos, MultimemPlanKind::Generic};
        MultimemLaunchAttrs list;
        list.configure(blocks, driver, policy, domain, spread, pdl);
        cudaEvent_t event = reinterpret_cast<cudaEvent_t>(&cases);
        if (eager && driver >= 12030) list.appendLaunchEvent(event);
        assert(list.count <= sizeof(list.attrs) / sizeof(list.attrs[0]));
        unsigned i = 0;
        const auto& dim = list.attrs[i++];
        assert(dim.id == cudaLaunchAttributeClusterDimension);
        assert(dim.val.clusterDim.x == unsigned(blocks) && dim.val.clusterDim.y == 1 && dim.val.clusterDim.z == 1);
        if (spread) {
          const auto& attr = list.attrs[i++];
          assert(attr.id == cudaLaunchAttributeClusterSchedulingPolicyPreference);
          assert(attr.val.clusterSchedulingPolicyPreference == cudaClusterSchedulingPolicySpread);
        }
        const auto& memory = list.attrs[i++];
        assert(memory.id == cudaLaunchAttributeMemSyncDomain);
        assert(int(memory.val.memSyncDomain) == (qos ? 0 : domain));
        if (pdl && driver >= 12030) {
          const auto& attr = list.attrs[i++];
          assert(attr.id == cudaLaunchAttributeProgrammaticStreamSerialization);
          assert(attr.val.programmaticStreamSerializationAllowed == 1);
        }
#if CUDART_VERSION >= 13000
        if (cc >= 100 && driver >= 13000) {
          const auto& attr = list.attrs[i++];
          assert(attr.id == cudaLaunchAttributeNvlinkUtilCentricScheduling);
          assert(attr.val.nvlinkUtilCentricScheduling == unsigned(nvlink));
        }
#endif
        if (eager && driver >= 12030) {
          const auto& attr = list.attrs[i++];
          assert(attr.id == cudaLaunchAttributeLaunchCompletionEvent);
          assert(attr.val.launchCompletionEvent.event == event && attr.val.launchCompletionEvent.flags == 0);
        }
        assert(i == list.count);
        ++cases;
      }
    }
  }
  std::fprintf(stderr, "Persistent launch attributes passed %u host cases\n", cases);
}
