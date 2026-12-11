#pragma once

#include "strata/core/qwen4_micro_pipeline.hpp"
#include "strata/core/qwen4_token_tree.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::core {

enum class Qwen4TreeExecution { Serial, MicroPipeline, Invalid };

inline Qwen4TreeExecution qwen4_tree_execution() {
    const char* value = std::getenv("STRATA_QWEN4_TREE_MICRO");
    if (!value || !std::strcmp(value, "0")) return Qwen4TreeExecution::Serial;
    return !std::strcmp(value, "1") ? Qwen4TreeExecution::MicroPipeline : Qwen4TreeExecution::Invalid;
}
inline bool qwen4_tree_micro_requested() { return qwen4_tree_execution() != Qwen4TreeExecution::Serial; }
inline int qwen4_tree_micro_fixed_budget() {
    const char* value = std::getenv("STRATA_DFLASH2_T");
    return value && value[0] >= '2' && value[0] <= '8' && !value[1] ? value[0] - '0' : -1;
}

// Node IDs never change. A checkpoint is needed only when a child cannot use
// its parent's registers: a non-adjacent child or the first row of a group.
// Four slots suffice for every topological tree of at most eight nodes. Slots
// belong to ONE GDN layer for the whole window, not to the shared layer scratch.
// A slot may be reused at the last child's row, after that child loads it.
struct Qwen4TreeMicroPlan {
    static constexpr int kSlots = 4;
    int32_t n = 0;
    int32_t groups = 0;
    int32_t begin[5] = {};
    int32_t slot[8] = {};
    uint32_t save_mask = 0;
};

inline Qwen4TreeMicroPlan qwen4_tree_micro_plan(const Qwen4TokenTree& input, int cap) {
    if (cap != 2 && cap != 4) throw std::invalid_argument("tree micro: group cap must be 2 or 4");
    const auto tree = qwen4_token_tree(input.parent, input.token, input.n);
    Qwen4TreeMicroPlan plan;
    plan.n = tree.n;
    plan.groups = qwen4_micro_pipeline_groups(tree.n, cap);
    std::fill(std::begin(plan.slot), std::end(plan.slot), -1);
    int group[8] = {}, last[8], expires[Qwen4TreeMicroPlan::kSlots];
    std::fill(std::begin(last), std::end(last), -1);
    std::fill(std::begin(expires), std::end(expires), -1);
    for (int g = 0; g <= plan.groups; ++g)
        plan.begin[g] = qwen4_micro_pipeline_begin(tree.n, plan.groups, g);
    for (int g = 0; g < plan.groups; ++g)
        for (int row = plan.begin[g]; row < plan.begin[g + 1]; ++row) group[row] = g;
    for (int child = 1; child < tree.n; ++child) {
        const int parent = tree.parent[child];
        if (child != parent + 1 || group[child] != group[parent])
            last[parent] = std::max(last[parent], child);
    }
    for (int row = 0; row < tree.n; ++row) {
        if (last[row] < 0) continue;
        int slot = 0;
        while (slot < Qwen4TreeMicroPlan::kSlots && expires[slot] > row) ++slot;
        if (slot == Qwen4TreeMicroPlan::kSlots) throw std::logic_error("tree micro: checkpoint coloring overflow");
        plan.slot[row] = slot;
        plan.save_mask |= 1u << row;
        expires[slot] = last[row];
    }
    return plan;
}

} // namespace strata::core
