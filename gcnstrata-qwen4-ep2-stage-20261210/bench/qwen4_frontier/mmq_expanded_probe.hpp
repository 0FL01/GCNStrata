#pragma once
#include "strata/prefill/moe_mmq.hpp"
#include "q4k_expanded_layout.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::prefill::mmq::probe {
// One owner-local layer scratch allocation. Caller owns its allocation, poison,
// active mask and stream lifetime. No per-model cache or persistent auxiliary.
struct Q4KExpandedLayer {
    void* codes = nullptr;
    std::size_t capacity = 0;
    const void* original = nullptr;
    std::size_t expert_stride = 0;
    std::size_t original_bytes = 0;
    std::uint64_t active[4] = {};
};

// Always called inside the full-chain timing, once per candidate invocation.
void expand_q4k_gu(const Q4KExpandedLayer& layer, void* stream);
// Only Q4_K GU at the original selected J and original rectangular CTA grid.
bool try_run_q4k_expanded(const Product& product, const Q4KExpandedLayer& layer, void* stream);
// Same consumer/metadata/grid; native packed qs unpack cooperatively into LDS.
bool try_run_q4k_lds_unpack(const Product& product, const Q4KExpandedLayer& layer, void* stream);
} // namespace strata::prefill::mmq::probe
