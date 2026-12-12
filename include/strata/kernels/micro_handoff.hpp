#pragma once

#include <cstdint>

namespace strata::kernels {
// Scalar ready word, not a slot index. Only the opt-in T8 partition can
// produce the fifth epoch; the verifier checks that before graph capture.
inline constexpr int kMicroMaxGroups = 5;
constexpr bool micro_handoff_epoch_valid(uint32_t value) {
    return value >= 1 && value <= kMicroMaxGroups;
}
} // namespace strata::kernels
