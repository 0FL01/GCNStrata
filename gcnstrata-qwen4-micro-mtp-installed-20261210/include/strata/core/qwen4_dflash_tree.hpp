#pragma once

#include "strata/core/qwen4_token_tree.hpp"
#include <cmath>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

namespace strata::core {

// Candidate-only translation of the reviewed CPU discriminator. The scores are
// existing native selector edges, not target predictions. Depth zero uses
// predecessor slot zero; subsequent depths use the parent's native top16 slot.
inline Qwen4TokenTree qwen4_dflash_tree(int32_t anchor, const int32_t* candidates,
                                       const float* edges, int steps, int budget) {
    constexpr int Top = 16;
    if (!candidates || !edges || anchor < 0 || anchor >= 248320 || steps < 1 || steps > 7 ||
        budget < 2 || budget > Qwen4TokenTree::kMax)
        throw std::invalid_argument("Qwen4 DFlash tree: invalid proposal extent");
    for (int d = 0; d < steps; ++d)
        for (int j = 0; j < Top; ++j) {
            const int id = candidates[d * Top + j];
            if (id < 0 || id >= 248320) throw std::invalid_argument("Qwen4 DFlash tree: candidate ID");
            for (int k = 0; k < j; ++k)
                if (id == candidates[d * Top + k])
                    throw std::invalid_argument("Qwen4 DFlash tree: duplicate candidate");
        }
    using Item = std::tuple<double, int, int, int, int32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> frontier;
    int32_t parents[8] = {-1}, tokens[8] = {anchor};
    int depth[8] = {}, slot[8] = {};
    double log_p[8] = {};
    auto expand = [&](int parent) {
        const int d = depth[parent];
        if (d == steps) return;
        const float* score = edges + (d * Top + (d ? slot[parent] : 0)) * Top;
        double peak = -INFINITY;
        for (int j = 0; j < Top; ++j) {
            if (!std::isfinite(score[j])) throw std::invalid_argument("Qwen4 DFlash tree: nonfinite edge");
            peak = std::max(peak, double(score[j]));
        }
        double sum = 0.0;
        for (int j = 0; j < Top; ++j) sum += std::exp(double(score[j]) - peak);
        const double normalizer = std::log(sum);
        for (int j = 0; j < Top; ++j) {
            const double probability = log_p[parent] + ((double(score[j]) - peak) - normalizer);
            frontier.emplace(-probability, d + 1, parent, j, candidates[d * Top + j]);
        }
    };
    expand(0);
    for (int i = 1; i < budget; ++i) {
        if (frontier.empty()) throw std::runtime_error("Qwen4 DFlash tree: exhausted frontier");
        const auto [negative, d, parent, s, token] = frontier.top(); frontier.pop();
        parents[i] = parent; tokens[i] = token; depth[i] = d; slot[i] = s; log_p[i] = -negative;
        expand(i);
    }
    return qwen4_token_tree(parents, tokens, budget);
}

} // namespace strata::core
