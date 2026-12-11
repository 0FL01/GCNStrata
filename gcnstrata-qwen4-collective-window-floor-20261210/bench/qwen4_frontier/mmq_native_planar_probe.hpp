// Explicit benchmark target only. No runtime call site or environment switch.
#pragma once
#include "mmq_bucketed_probe.hpp"
#include "native_planar_layout.hpp"

namespace strata::prefill::mmq::probe {
struct Q6NativePlanarLayer {
    const void* planes=nullptr;
    std::size_t plane_bytes=0;
    const void* canonical=nullptr;
    std::size_t canonical_bytes=0, canonical_expert_stride=0, down_offset=0;
};
void run_q6_native_planar_bucketed(const BucketRequest& request,
                                 const Q6NativePlanarLayer& layer,
                                 void* stream, BucketReceipt* receipt=nullptr);
} // namespace strata::prefill::mmq::probe
