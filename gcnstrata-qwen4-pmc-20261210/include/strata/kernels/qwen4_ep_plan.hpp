#pragma once

#include <cstdint>

namespace strata::kernels {

// First-seen expert groups, with every contribution retaining its original
// token/top-k slot. Shared by the CPU oracle and the paired GPU helper.
constexpr int kQwen4EpCap = 64;
struct alignas(16) Qwen4EpPlan {
    unsigned long long ptr[kQwen4EpCap];
    int32_t start[kQwen4EpCap + 1];
    int32_t dst[kQwen4EpCap], tok[kQwen4EpCap], row[kQwen4EpCap], counts[4];
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_EP_HD __host__ __device__
#else
#define STRATA_EP_HD
#endif

STRATA_EP_HD inline void qwen4_ep_plan_fill(const int32_t* ids, int entries,
    int parity, bool compact, const unsigned long long* expert_ptr, Qwen4EpPlan& plan) {
    plan.counts[0] = plan.counts[1] = plan.counts[2] = plan.counts[3] = 0;
    plan.start[0] = 0;
    if (entries < 1 || entries > kQwen4EpCap || (entries % 8) || (parity != 0 && parity != 1)) {
        plan.counts[2] = 1;
        return;
    }
    int groups = 0, rows = 0;
    for (int i = 0; i < entries; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= 256) { plan.counts[2] = 1; continue; }
        if ((e & 1) != parity) continue;
        bool first = true;
        for (int j = 0; j < i; ++j) if (ids[j] == e) first = false;
        if (!first) continue;
        if (expert_ptr[e] == 0) { plan.counts[2] = 1; continue; }
        plan.ptr[groups] = expert_ptr[e];
        plan.start[groups] = rows;
        for (int j = i; j < entries; ++j) if (ids[j] == e) {
            plan.dst[rows] = compact ? rows : j;
            plan.row[rows] = j;
            plan.tok[rows] = j / 8;
            ++rows;
        }
        ++groups;
    }
    plan.start[groups] = rows;
    plan.counts[0] = groups;
    plan.counts[1] = rows;
}

#undef STRATA_EP_HD
} // namespace strata::kernels
