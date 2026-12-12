#pragma once

#include "strata/kernels/micro_handoff.hpp"

#include <cstdlib>
#include <cstring>

namespace strata::core {
// Whole-stage microbatches within one already-proposed verifier window.
// Invalid values remain requested so startup rejects them instead of silently
// selecting the ordinary runtime. No prediction of a later window is involved.
inline int qwen4_micro_pipeline_setting() {
    const char* value = std::getenv("STRATA_Q4_MICROPIPE");
    if (!value || !std::strcmp(value, "0")) return 0;
    if (!std::strcmp(value, "2")) return 2;
    if (!std::strcmp(value, "4")) return 4;
    return -1;
}
inline bool qwen4_micro_pipeline_requested() { return qwen4_micro_pipeline_setting() != 0; }
constexpr int qwen4_micro_pipeline_groups(int T, int setting) {
    // Keep at least two rows per group; one-row groups gave no narrow gain.
    const int useful_groups = T >= 4 ? T / 2 : 1;
    return useful_groups < setting ? useful_groups : setting;
}
constexpr int qwen4_micro_pipeline_begin(int T, int G, int group) {
    return (T * group + G - 1) / G;
}

// Research only: split one pair into two singles and vary their placement,
// or split both pairs at T4. The sum selects exactly one verifier width.
struct Qwen4MicroShape {
    const char* rows = nullptr;
    int width = 0;
    int count = 0;

    bool valid(int setting, int capacity) const {
        return !rows || (setting == 4 && capacity == 8 && count > 0);
    }
    bool matches(int T) const { return count > 0 && width == T; }
    int begin(int i) const {
        int offset = 0;
        for (int j = 0; j < i; ++j) offset += rows[j] - '0';
        return offset;
    }
};
inline Qwen4MicroShape qwen4_micro_shape(const char* rows = std::getenv("STRATA_Q4_MICRO_SHAPE")) {
    if (!rows || !std::strcmp(rows, "0")) return {};
    int count = 0, singles = 0, width = 0;
    for (; rows[count]; ++count) {
        if (count >= kernels::kMicroMaxGroups || (rows[count] != '1' && rows[count] != '2')) return {rows};
        singles += rows[count] == '1';
        width += rows[count] - '0';
    }
    if ((singles == 2 && count >= 3) || (singles == 4 && count == 4)) return {rows, width, count};
    return {rows}; // invalid, not disabled
}
} // namespace strata::core
