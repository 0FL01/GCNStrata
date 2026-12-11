#pragma once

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
// A strictly increasing list of window widths, e.g. 2345. Only MICRO4
// changes its partition; the draft and full-window commit stay serial.
inline int qwen4_anchor_mask(const char* widths, int setting) {
    if (!widths || !std::strcmp(widths, "0")) return 0;
    if (setting != 4 || !*widths) return -1;
    int mask = 0;
    char prev = '1';
    for (; *widths; ++widths) {
        if (*widths <= prev || *widths > '8') return -1;
        prev = *widths;
        mask |= 1 << (*widths - '0');
    }
    return mask;
}
inline int qwen4_anchor_mask() {
    return qwen4_anchor_mask(std::getenv("STRATA_Q4_ANCHOR_WIDTHS"), qwen4_micro_pipeline_setting());
}
struct Qwen4MicroPartition {
    int rows, groups;
    bool anchor;
    constexpr int begin(int group) const {
        if (!anchor) return qwen4_micro_pipeline_begin(rows, groups, group);
        return group == 0 ? 0 : 1 + qwen4_micro_pipeline_begin(rows - 1, groups - 1, group - 1);
    }
};
constexpr Qwen4MicroPartition qwen4_micro_partition(int T, int setting, int mask) {
    // One anchor + balanced suffix. T2 is the only singleton suffix.
    if (T >= 2 && T <= 8 && setting == 4 && mask > 0 && (mask & (1 << T)))
        return {T, 1 + qwen4_micro_pipeline_groups(T - 1, 3), true};
    return {T, qwen4_micro_pipeline_groups(T, setting), false};
}
} // namespace strata::core
