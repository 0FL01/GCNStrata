// Explicit micro target only. No runtime policy or production call site.
#pragma once
#include "strata/prefill/moe_mmq.hpp"

namespace strata::prefill::mmq::probe {
constexpr int kMaxExperts = 256, kMaxGroups = 16;
struct Group {
    int first = 0, n = 0, max_rows = 0;
};
struct BucketRequest {
    Product product; // absolute bounds and full-layer total_rows for GU or down
    const void* weights[kMaxExperts] = {};
    Group groups[kMaxGroups];
    int group_count = 0;
};
struct BucketReceipt {
    int selected_j_groups[65] = {};
    uint64_t launches = 0, ctas = 0, rectangular_ctas = 0;
};
void run_bucketed(const BucketRequest& request, void* stream, BucketReceipt* receipt = nullptr);
} // namespace strata::prefill::mmq::probe
